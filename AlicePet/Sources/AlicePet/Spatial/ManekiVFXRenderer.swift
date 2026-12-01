import Foundation
import Metal
import QuartzCore
import simd

/// Pure-Swift Metal 3D/2D VFX runtime for `maneki-vfx/0` JSON effects.
///
/// - **Zero idle cost**: Allocates 0 GPU buffers and encodes 0 draw calls when no effect is active.
/// - **Hardware depth occlusion**: 3D effects (`space == "3d"`) depth-test against our shared
///   `depth32Float` buffer (`depthWrite = false`), naturally weaving behind & in front of VRM + furniture.
/// - **Formula-of-time particles**: Deterministic stateless evaluation at any `t` (identical at 20/30/60 FPS
///   and instant random-access scrubbing for headless verification snapshots).
@MainActor
final class ManekiVFXRenderer {
    struct MeshUniforms {
        var modelMatrix: simd_float4x4
        var viewProjMatrix: simd_float4x4
        var cameraPosAndTime: SIMD4<Float>
        var params: SIMD4<Float> // x=life, y=opacity, z=emission, w=erodeAmount
        var flags: SIMD4<Float>  // x=is2D
    }

    struct ParticleInstance {
        var centerAndSize: SIMD4<Float>
        var colorAndAlpha: SIMD4<Float>
        var shapeParams: SIMD4<Float>  // x=aspect, y=spinRad, z=tumbleCos, w=shapeCode
        var axisAndShade: SIMD4<Float> // xyz=unused, w=shadeDarken
    }

    struct ParticleUniforms {
        var viewProjMatrix: simd_float4x4
        var camRightAndIs2D: SIMD4<Float>
        var camUpAndPad: SIMD4<Float>
        var viewportSizeAndPad: SIMD4<Float>
    }

    private struct ProceduralMesh {
        let posBuffer: MTLBuffer
        let normBuffer: MTLBuffer
        let uvBuffer: MTLBuffer
        let vertexCount: Int
    }

    private struct CompiledLayer {
        let spec: ManekiLayerSpec
        let compiledMat: ManekiVFXCompiler.CompiledMaterial?
        let mesh: ProceduralMesh?
    }

    private struct ActiveEffect {
        let id: String
        let url: URL?
        let doc: ManekiVFXDocument
        let palette: [String: String]
        let layers: [CompiledLayer]
        var elapsed: Float = 0.0
        var totalAge: Float = 0.0
        var ttl: Float? = nil
        var anchor: BodyBoneAnchor = .world
        var scale: Float = 1.0
        var fadeOutSeconds: Float = 0.45
        /// Optional fixed world-space anchor (used by click/tap effects spawned at an exact 3D point).
        var worldPosition: SIMD3<Float>? = nil
        /// Optional hue tint applied to palette + particle colors without changing brightness/alpha.
        var tintColor: SIMD3<Float>? = nil

        var envelopeAlpha: Float {
            let fadeIn = min(totalAge / 0.18, 1.0)
            guard let ttl else { return fadeIn }
            let rem = ttl - totalAge
            if rem <= 0 { return 0 }
            let fadeOut = min(rem / max(fadeOutSeconds, 0.05), 1.0)
            return fadeIn * fadeOut
        }
    }

    private let device: MTLDevice
    private var compiler: ManekiVFXCompiler
    private let colorFormat: MTLPixelFormat
    private let depthFormat: MTLPixelFormat
    private let depthState3D: MTLDepthStencilState
    private let depthState2D: MTLDepthStencilState

    private var activeEffects: [ActiveEffect] = []

    /// Hard GPU safety limits for M1 16GB frame budget.
    private static let maxConcurrentEffects = 6
    private static let maxLayersPerEffect = 10

    var activeEffectName: String? { activeEffects.last?.doc.name }
    var activeEffectURL: URL? { activeEffects.last?.url }
    var activeEffectNames: [String] { activeEffects.map { $0.doc.name } }
    var isActive: Bool { !activeEffects.isEmpty }

    /// Curated dreamy anime click palettes (Repi-inspired): periwinkle ice, sakura pink,
    /// starlight gold, dreamy lavender, mint aqua.
    static let clickPalettes: [SIMD3<Float>] = [
        SIMD3<Float>(0.68, 0.78, 1.00),
        SIMD3<Float>(1.00, 0.68, 0.82),
        SIMD3<Float>(1.00, 0.88, 0.56),
        SIMD3<Float>(0.82, 0.68, 1.00),
        SIMD3<Float>(0.58, 0.96, 0.88),
    ]
    private static let clickEffectNames = ["click_sparkle", "click_hearts", "click_petals", "click_ripple"]
    private static let softClickEffectNames = ["click_hearts", "click_sparkle"]
    private static let softClickPaletteIndices = [1, 3, 2] // sakura, lavender, gold

    /// Anti-repeat memory for `spawnRandomClickEffect`.
    private(set) var lastClickEffectName: String?
    private(set) var lastClickPaletteIndex: Int?

    init(device: MTLDevice, colorFormat: MTLPixelFormat = .bgra8Unorm, depthFormat: MTLPixelFormat = .depth32Float) throws {
        self.device = device
        self.colorFormat = colorFormat
        self.depthFormat = depthFormat
        self.compiler = ManekiVFXCompiler(device: device, colorFormat: colorFormat, depthFormat: depthFormat)

        let ds3 = MTLDepthStencilDescriptor()
        ds3.depthCompareFunction = .lessEqual
        ds3.isDepthWriteEnabled = false
        guard let state3 = device.makeDepthStencilState(descriptor: ds3) else {
            throw NSError(domain: "AlicePet.ManekiVFX", code: 10, userInfo: nil)
        }
        self.depthState3D = state3

        let ds2 = MTLDepthStencilDescriptor()
        ds2.depthCompareFunction = .always
        ds2.isDepthWriteEnabled = false
        guard let state2 = device.makeDepthStencilState(descriptor: ds2) else {
            throw NSError(domain: "AlicePet.ManekiVFX", code: 11, userInfo: nil)
        }
        self.depthState2D = state2
    }

    /// Discovers `.vfx.json` files in `<workspace>/vfx/` and `~/Library/Application Support/AlicePet/vfx/`.
    static func discoverEffects() -> [URL] {
        let dirs: [URL] = [
            AppPaths.primaryWorkspaceRoot().appendingPathComponent("vfx", isDirectory: true),
            AppPaths.applicationSupportRoot.appendingPathComponent("vfx", isDirectory: true),
        ]
        var found: [URL] = []
        var seen = Set<String>()
        for dir in dirs where FileManager.default.fileExists(atPath: dir.path) {
            let items = (try? FileManager.default.contentsOfDirectory(
                at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
            )) ?? []
            for item in items where item.lastPathComponent.lowercased().hasSuffix(".vfx.json") {
                let key = item.lastPathComponent.lowercased()
                if seen.insert(key).inserted { found.append(item) }
            }
        }
        return found.sorted { $0.lastPathComponent.localizedCaseInsensitiveCompare($1.lastPathComponent) == .orderedAscending }
    }

    @discardableResult
    func loadEffect(from url: URL) throws -> String {
        try spawnEffect(from: url, anchor: .world, ttl: nil, scale: 1.0, replaceExisting: true)
    }

    @discardableResult
    func spawnEffect(
        from url: URL,
        anchor: BodyBoneAnchor = .world,
        ttl: Float? = nil,
        scale: Float = 1.0,
        replaceExisting: Bool = false,
        worldPosition: SIMD3<Float>? = nil,
        tintColor: SIMD3<Float>? = nil
    ) throws -> String {
        let t0 = CACurrentMediaTime()
        let data = try Data(contentsOf: url)
        let doc = try JSONDecoder().decode(ManekiVFXDocument.self, from: data)
        try compiler.ensureParticlePipelines()

        let palette = Self.tintedPalette(doc.palette ?? [:], tint: tintColor)
        let tintCacheKey = tintColor.map { Self.tintCacheKey($0) } ?? ""
        var compiledLayers: [CompiledLayer] = []
        var customShaderCount = 0

        for layer in doc.layers.prefix(Self.maxLayersPerEffect) {
            switch layer.type.lowercased() {
            case "sprite":
                let key = "\(doc.name)/\(layer.id)/\(url.path)\(tintCacheKey)"
                let mat = try compiler.compileMaterial(spec: layer.material, palette: palette, cacheKey: key)
                customShaderCount += 1
                let mesh = makeQuadMesh(isXZPlane: (layer.plane ?? "").lowercased() == "xz")
                compiledLayers.append(CompiledLayer(spec: layer, compiledMat: mat, mesh: mesh))

            case "mesh_shell":
                let key = "\(doc.name)/\(layer.id)/\(url.path)\(tintCacheKey)"
                let mat = try compiler.compileMaterial(spec: layer.material, palette: palette, cacheKey: key)
                customShaderCount += 1
                let mesh = makeShellMesh(spec: layer.mesh)
                compiledLayers.append(CompiledLayer(spec: layer, compiledMat: mat, mesh: mesh))

            case "burst":
                compiledLayers.append(CompiledLayer(spec: layer, compiledMat: nil, mesh: nil))

            default:
                continue
            }
        }

        let slotID = "\(doc.name)@\(anchor.rawValue)"
        let newSlot = ActiveEffect(
            id: slotID,
            url: url,
            doc: doc,
            palette: palette,
            layers: compiledLayers,
            elapsed: 0.0,
            totalAge: 0.0,
            ttl: ttl,
            anchor: anchor,
            scale: max(0.1, min(scale, 4.0)),
            worldPosition: worldPosition,
            tintColor: tintColor
        )
        if replaceExisting {
            activeEffects = [newSlot]
        } else {
            activeEffects.removeAll { $0.id == slotID }
            if activeEffects.count >= Self.maxConcurrentEffects {
                activeEffects.removeFirst()
            }
            activeEffects.append(newSlot)
        }
        let ms = (CACurrentMediaTime() - t0) * 1000.0
        let ttlDesc = ttl.map { String(format: "%.1fs", $0) } ?? "loop"
        let anchorDesc = worldPosition.map { String(format: "world(%.2f,%.2f,%.2f)", $0.x, $0.y, $0.z) } ?? anchor.rawValue
        let tintDesc = tintColor == nil ? "" : ", tinted"
        let summary = "Spawned '\(doc.name)' (anchor=\(anchorDesc), ttl=\(ttlDesc), space=\(doc.is3D ? "3d" : "2d"), layers=\(compiledLayers.count), customMSL=\(customShaderCount)\(tintDesc)) in \(String(format: "%.1f", ms))ms"
        AppLogger.shared.info("ManekiVFX", summary)
        return summary
    }

    /// Spawns a short, snappy world-space click/tap VFX that never repeats the same
    /// shape + palette pair twice in a row. `preferHearts` biases head-pat clicks toward
    /// soft hearts/sparkles in sakura, lavender and gold tones.
    @discardableResult
    func spawnRandomClickEffect(at worldPosition: SIMD3<Float>, preferHearts: Bool = false) -> String? {
        let softHit = preferHearts && Double.random(in: 0..<1) < 0.6

        let shapes = softHit ? Self.softClickEffectNames : Self.clickEffectNames
        let shapePool = shapes.filter { $0 != lastClickEffectName }
        guard let chosenName = (shapePool.isEmpty ? shapes : shapePool).randomElement() else { return nil }

        let paletteIndices = softHit ? Self.softClickPaletteIndices : Array(Self.clickPalettes.indices)
        let palettePool = paletteIndices.filter { $0 != lastClickPaletteIndex }
        guard let paletteIndex = (palettePool.isEmpty ? paletteIndices : palettePool).randomElement() else { return nil }

        guard let url = Self.resolveEffectURL(named: chosenName) else { return nil }
        let summary = try? spawnEffect(
            from: url,
            anchor: .world,
            ttl: 0.95,
            scale: 0.85,
            replaceExisting: false,
            worldPosition: worldPosition,
            tintColor: Self.clickPalettes[paletteIndex]
        )
        if summary != nil {
            lastClickEffectName = chosenName
            lastClickPaletteIndex = paletteIndex
        }
        return summary
    }

    // MARK: - Tint Helpers (brightness-preserving hue shift)

    /// Moves `color` toward `tint` in hue/chroma while keeping the original peak channel
    /// (perceived glow energy), so particles take the palette color without dimming or
    /// losing alpha. Pure white cores keep a clean bright cast instead of going muddy.
    static func tintedColor(_ color: SIMD3<Float>, tint: SIMD3<Float>, amount: Float = 0.45) -> SIMD3<Float> {
        let basePeak = max(max(color.x, color.y), color.z)
        let tintPeak = max(max(tint.x, tint.y), tint.z)
        guard basePeak > 0.02, tintPeak > 0.02 else { return color }
        let matched = tint * (basePeak / tintPeak)
        let k = min(max(amount, 0), 1)
        let mixed = simd_mix(color, matched, SIMD3<Float>(repeating: k))
        let mixedPeak = max(max(mixed.x, mixed.y), mixed.z)
        guard mixedPeak > 0.02 else { return mixed }
        return mixed * (basePeak / mixedPeak)
    }

    /// Tints every palette entry once at spawn time so both mesh sprites (baked MSL
    /// constants) and burst particles (`$token` colors) share the same hue.
    private static func tintedPalette(_ palette: [String: String], tint: SIMD3<Float>?) -> [String: String] {
        guard let tint, !palette.isEmpty else { return palette }
        var out = palette
        for (key, value) in palette {
            let base = ManekiPaletteResolver.resolveColor(value, palette: palette)
            out[key] = hexString(tintedColor(base, tint: tint, amount: 0.7))
        }
        return out
    }

    private static func hexString(_ color: SIMD3<Float>) -> String {
        let r = Int((min(max(color.x, 0), 1) * 255).rounded())
        let g = Int((min(max(color.y, 0), 1) * 255).rounded())
        let b = Int((min(max(color.z, 0), 1) * 255).rounded())
        return String(format: "#%02x%02x%02x", r, g, b)
    }

    private static func tintCacheKey(_ tint: SIMD3<Float>) -> String {
        let r = Int((min(max(tint.x, 0), 1) * 255).rounded())
        let g = Int((min(max(tint.y, 0), 1) * 255).rounded())
        let b = Int((min(max(tint.z, 0), 1) * 255).rounded())
        return String(format: "_t%02x%02x%02x", r, g, b)
    }

    static func resolveEffectURL(named name: String) -> URL? {
        let lower = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lower.isEmpty { return nil }
        if FileManager.default.fileExists(atPath: name) {
            return URL(fileURLWithPath: name)
        }
        return discoverEffects().first { url in
            let base = url.lastPathComponent.lowercased()
            let stem = base.replacingOccurrences(of: ".vfx.json", with: "")
            return base == lower || stem == lower || stem.contains(lower)
        }
    }

    func clear() {
        activeEffects.removeAll()
    }

    /// Drops the compiled `maneki-vfx/0` material/pipeline cache so an edited `vfx/*.vfx.json`
    /// recompiles fresh from disk on its next spawn. Live active slots keep the already-compiled
    /// pipelines they hold, so a hot reload never blanks an effect that is currently playing.
    func clearEffectCache() {
        let activeCount = activeEffects.count
        compiler = ManekiVFXCompiler(device: device, colorFormat: colorFormat, depthFormat: depthFormat)
        try? compiler.ensureParticlePipelines()
        AppLogger.shared.info("ManekiVFX", "Cleared VFX effect cache (active slots kept: \(activeCount)) — edited *.vfx.json recompiles on next spawn")
    }

    func setElapsed(_ seconds: Float) {
        let clamped = max(0, seconds)
        for i in activeEffects.indices {
            activeEffects[i].elapsed = clamped
            activeEffects[i].totalAge = max(activeEffects[i].totalAge, clamped)
        }
    }

    func advance(dt: TimeInterval) {
        guard !activeEffects.isEmpty else { return }
        let step = Float(max(0, min(dt, 0.1)))
        for i in activeEffects.indices {
            activeEffects[i].elapsed += step
            activeEffects[i].totalAge += step
            if activeEffects[i].doc.isLooping {
                let dur = max(activeEffects[i].doc.resolvedDuration, 0.1)
                activeEffects[i].elapsed = activeEffects[i].elapsed.truncatingRemainder(dividingBy: dur)
            } else if activeEffects[i].ttl == nil && activeEffects[i].elapsed > activeEffects[i].doc.resolvedDuration + 0.8 {
                activeEffects[i].elapsed = 0
            }
        }
        activeEffects.removeAll { fx in
            if let ttl = fx.ttl, fx.totalAge >= ttl {
                return true
            }
            return false
        }
    }

    func encode(
        commandBuffer: MTLCommandBuffer,
        colorTexture: MTLTexture,
        resolveTexture: MTLTexture?,
        depthTexture: MTLTexture,
        viewMatrix: simd_float4x4,
        projectionMatrix: simd_float4x4,
        cameraWorldPos: SIMD3<Float>,
        anchorWorldPos: SIMD3<Float>,
        resolveAnchor: ((BodyBoneAnchor) -> SIMD3<Float>)? = nil
    ) {
        guard !activeEffects.isEmpty else { return }
        let sampleCount = colorTexture.sampleCount
        let isMSAA = sampleCount > 1

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = colorTexture
        rpd.colorAttachments[0].loadAction = .load
        if isMSAA, let resolve = resolveTexture {
            rpd.colorAttachments[0].resolveTexture = resolve
            rpd.colorAttachments[0].storeAction = .storeAndMultisampleResolve
        } else {
            rpd.colorAttachments[0].storeAction = .store
        }
        rpd.depthAttachment.texture = depthTexture
        rpd.depthAttachment.loadAction = .load
        rpd.depthAttachment.storeAction = .store

        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else { return }
        enc.setCullMode(.none)

        let viewProj = projectionMatrix * viewMatrix
        let camRight = SIMD3<Float>(viewMatrix.columns.0.x, viewMatrix.columns.1.x, viewMatrix.columns.2.x)
        let camUp = SIMD3<Float>(viewMatrix.columns.0.y, viewMatrix.columns.1.y, viewMatrix.columns.2.y)
        let viewportSize = SIMD2<Float>(Float(colorTexture.width), Float(colorTexture.height))

        for fx in activeEffects {
            guard !fx.layers.isEmpty else { continue }
            let envAlpha = fx.envelopeAlpha
            if envAlpha <= 0.001 { continue }

            let is3D = fx.doc.is3D
            let t = fx.elapsed
            let docDur = fx.doc.resolvedDuration
            let resolvedOrigin = fx.worldPosition ?? resolveAnchor?(fx.anchor) ?? anchorWorldPos

            enc.setDepthStencilState(is3D ? depthState3D : depthState2D)

            for layer in fx.layers {
                let s = layer.spec
                let layerLife = s.life ?? docDur
                let localT = t - s.startTime
                if !fx.doc.isLooping && (localT < 0 || localT > layerLife + (s.lifetime?.maxVal ?? 0)) {
                    continue
                }
                let normLife = fx.doc.isLooping
                    ? ((t / max(layerLife, 0.01)).truncatingRemainder(dividingBy: 1.0))
                    : min(max(localT / max(layerLife, 0.01), 0.0), 1.0)

                if s.type.lowercased() == "burst" {
                    encodeBurstLayer(
                        encoder: enc, spec: s, doc: fx.doc, palette: fx.palette,
                        elapsed: t, viewProj: viewProj, camRight: camRight, camUp: camUp,
                        viewportSize: viewportSize, anchorWorldPos: resolvedOrigin,
                        effectScale: fx.scale, envelopeAlpha: envAlpha,
                        tintColor: fx.tintColor, isMSAA: isMSAA
                    )
                } else if let mat = layer.compiledMat, let mesh = layer.mesh {
                    if !fx.doc.isLooping && (localT < 0 || localT > layerLife) { continue }
                    let pipe: MTLRenderPipelineState
                    if s.isMixBlend {
                        pipe = isMSAA ? mat.pipelineMixMSAA : mat.pipelineMixSingle
                    } else {
                        pipe = isMSAA ? mat.pipelineAddMSAA : mat.pipelineAddSingle
                    }
                    enc.setRenderPipelineState(pipe)

                    let opacity = (s.opacity?.evaluate(at: normLife) ?? 1.0) * envAlpha
                    let emission = s.material?.emission?.evaluate(at: normLife) ?? 1.0
                    let erodeVal = mat.erodeCurve?.evaluate(at: normLife) ?? 0.0

                    let modelMat: simd_float4x4
                    if is3D {
                        var sc = (s.scale?.evaluate(at: normLife) ?? SIMD3<Float>(repeating: 1.0)) * fx.scale
                        if s.type.lowercased() == "sprite", let sz = s.size {
                            let xy = sz.evaluateXY(at: normLife)
                            sc *= SIMD3<Float>(xy.x, xy.y, xy.y)
                        }
                        let worldOrigin = resolvedOrigin + s.positionVec * fx.scale
                        let isBillboard = (s.type.lowercased() == "sprite") && (s.billboard ?? true)
                        if isBillboard {
                            let camFwd = simd_normalize(simd_cross(camRight, camUp))
                            var m = matrix_identity_float4x4
                            m.columns.0 = SIMD4<Float>(camRight * sc.x, 0)
                            m.columns.1 = SIMD4<Float>(camUp * sc.y, 0)
                            m.columns.2 = SIMD4<Float>(camFwd * sc.z, 0)
                            m.columns.3 = SIMD4<Float>(worldOrigin, 1)
                            modelMat = m
                        } else {
                            var m = matrix_identity_float4x4
                            m.columns.0.x = sc.x
                            m.columns.1.y = sc.y
                            m.columns.2.z = sc.z
                            m.columns.3 = SIMD4<Float>(worldOrigin, 1)
                            modelMat = m
                        }
                    } else {
                        let szPx = (s.size?.evaluateScalar(at: normLife) ?? 120.0) * fx.scale
                        let sx = (szPx / max(viewportSize.x, 1.0)) * 2.0
                        let sy = (szPx / max(viewportSize.y, 1.0)) * 2.0
                        var m = matrix_identity_float4x4
                        m.columns.0.x = sx
                        m.columns.1.y = sy
                        modelMat = m
                    }

                    var u = MeshUniforms(
                        modelMatrix: modelMat,
                        viewProjMatrix: viewProj,
                        cameraPosAndTime: SIMD4<Float>(cameraWorldPos, t),
                        params: SIMD4<Float>(normLife, opacity, emission, erodeVal),
                        flags: SIMD4<Float>(is3D ? 0.0 : 1.0, 0, 0, 0)
                    )
                    enc.setVertexBuffer(mesh.posBuffer, offset: 0, index: 0)
                    enc.setVertexBuffer(mesh.normBuffer, offset: 0, index: 1)
                    enc.setVertexBuffer(mesh.uvBuffer, offset: 0, index: 2)
                    enc.setVertexBytes(&u, length: MemoryLayout<MeshUniforms>.stride, index: 3)
                    enc.setFragmentBytes(&u, length: MemoryLayout<MeshUniforms>.stride, index: 0)
                    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: mesh.vertexCount)
                }
            }
        }

        enc.endEncoding()
    }

    // MARK: - Stateless Analytical Burst Particle Evaluator

    private func encodeBurstLayer(
        encoder: MTLRenderCommandEncoder,
        spec s: ManekiLayerSpec,
        doc: ManekiVFXDocument,
        palette: [String: String],
        elapsed: Float,
        viewProj: simd_float4x4,
        camRight: SIMD3<Float>,
        camUp: SIMD3<Float>,
        viewportSize: SIMD2<Float>,
        anchorWorldPos: SIMD3<Float>,
        effectScale: Float = 1.0,
        envelopeAlpha: Float = 1.0,
        tintColor: SIMD3<Float>? = nil,
        isMSAA: Bool
    ) {
        let pipeOpt = s.isMixBlend
            ? (isMSAA ? compiler.particleMixMSAA : compiler.particleMixSingle)
            : (isMSAA ? compiler.particleAddMSAA : compiler.particleAddSingle)
        guard let pipe = pipeOpt else { return }

        let is3D = doc.is3D
        let lifeMin = s.lifetime?.minVal ?? 1.0
        let lifeMax = s.lifetime?.maxVal ?? 1.5
        let avgLife = max((lifeMin + lifeMax) * 0.5, 0.1)
        let isStream = (s.rate ?? 0) > 0
        let totalCount: Int
        if let fixedCount = s.count, fixedCount > 0 {
            totalCount = min(fixedCount, 320)
        } else if let rate = s.rate, rate > 0 {
            let span = (s.prewarm ?? false) ? avgLife : max(s.life ?? doc.resolvedDuration, avgLife)
            totalCount = max(4, min(Int((rate * span).rounded()), 320))
        } else {
            return
        }

        let seedBase = UInt32(max(1, s.seed ?? 17))
        let baseDir = s.directionVec
        let emitShape = (s.emit_shape ?? "point").lowercased()
        let emitSize = s.emitSizeVec
        let shapeCode = Self.shapeCode(for: s)
        let emissionVal = s.emission?.evaluate(at: 0.5) ?? 1.0
        let isTumble = (s.orient ?? "").lowercased() == "tumble"
        let shadeAmt = s.shade ?? 0.0

        var instances: [ParticleInstance] = []
        instances.reserveCapacity(totalCount)

        for i in 0..<totalCount {
            let h0 = Self.hash01(seedBase &+ UInt32(i) &* 747796405)
            let h1 = Self.hash01(seedBase &+ UInt32(i) &* 2891336453 &+ 13)
            let h2 = Self.hash01(seedBase &+ UInt32(i) &* 1181783497 &+ 29)
            let h3 = Self.hash01(seedBase &+ UInt32(i) &* 1597334677 &+ 53)
            let h4 = Self.hash01(seedBase &+ UInt32(i) &* 3812015801 &+ 97)
            let h5 = Self.hash01(seedBase &+ UInt32(i) &* 2246822519 &+ 131)

            let pLife = lifeMin + (lifeMax - lifeMin) * h0
            let age: Float
            if isStream && (s.prewarm ?? false) {
                let raw = (elapsed + h1 * pLife).truncatingRemainder(dividingBy: max(pLife, 0.05))
                age = raw < 0 ? raw + pLife : raw
            } else if isStream {
                let spawnWindow = max(s.life ?? doc.resolvedDuration, 0.05)
                let bornAt = s.startTime + h1 * spawnWindow
                age = elapsed - bornAt
                if age < 0 || age > pLife { continue }
            } else {
                age = elapsed - s.startTime
                if age < 0 || age > pLife { continue }
            }

            let u = min(max(age / max(pLife, 1e-4), 0.0), 1.0)
            let spd = (s.speed?.minVal ?? 0.5) + ((s.speed?.maxVal ?? 1.0) - (s.speed?.minVal ?? 0.5)) * h2
            let drag = max(s.drag ?? 0.0, 0.0)
            let dispDist = drag > 0.01 ? (spd * (1.0 - exp(-drag * age)) / drag) : (spd * age)

            // Spread around base direction
            let spread = s.spread ?? 0.25
            let randVec = SIMD3<Float>(h3 * 2 - 1, h4 * 2 - 1, is3D ? (h5 * 2 - 1) : 0)
            let velDir = simd_normalize(baseDir + randVec * (spread * 1.4))

            var pos: SIMD3<Float>
            var volFade: Float = 1.0
            if is3D {
                let origin = anchorWorldPos + s.positionVec
                var spawnOff = SIMD3<Float>.zero
                switch emitShape {
                case "volume", "box":
                    let bx = emitSize.x > 0 ? emitSize.x : 1.8
                    let by = emitSize.y > 0 ? emitSize.y : 1.6
                    let bz = emitSize.z > 0 ? emitSize.z : 1.6
                    spawnOff = SIMD3<Float>((h3 - 0.5) * bx, (h4 - 0.5) * by, (h5 - 0.5) * bz)
                case "ring":
                    let ang = h3 * 2.0 * .pi
                    let rad = max(emitSize.x, 0.35)
                    spawnOff = SIMD3<Float>(cos(ang) * rad, 0, sin(ang) * rad)
                case "sphere":
                    let rad = max(emitSize.x, 0.25) * pow(h2, 0.33)
                    spawnOff = simd_normalize(randVec + SIMD3<Float>(1e-4, 0, 0)) * rad
                default:
                    spawnOff = .zero
                }

                var rel = spawnOff + velDir * dispDist
                if let grav = s.gravity {
                    rel.y -= 0.5 * grav * age * age
                }
                if let sway = s.sway, sway > 0 {
                    let sr = (s.sway_rate?.minVal ?? 0.3) + ((s.sway_rate?.maxVal ?? 0.5) - (s.sway_rate?.minVal ?? 0.3)) * h1
                    rel.x += sin(elapsed * sr * 6.283 + h4 * 6.283) * sway
                    rel.z += cos(elapsed * sr * 6.283 + h5 * 6.283) * sway * 0.7
                }
                if let orbit = s.orbit {
                    let degPerSec = orbit.minVal + (orbit.maxVal - orbit.minVal) * h2
                    let rad = (degPerSec * .pi / 180.0) * age
                    let c = cos(rad), sn = sin(rad)
                    rel = SIMD3<Float>(rel.x * c - rel.z * sn, rel.y, rel.x * sn + rel.z * c)
                }
                if let attract = s.attract, attract > 0, let toArr = s.attract_to, toArr.count >= 3 {
                    let targetRel = SIMD3<Float>(toArr[0], toArr[1], toArr[2]) - s.positionVec
                    rel = simd_mix(rel, targetRel, SIMD3<Float>(repeating: min(attract * u, 0.85)))
                }
                if emitShape == "volume", emitSize.x > 0, emitSize.y > 0, emitSize.z > 0 {
                    rel.x = Self.wrapCentered(rel.x, span: emitSize.x)
                    rel.y = Self.wrapCentered(rel.y, span: emitSize.y)
                    rel.z = Self.wrapCentered(rel.z, span: emitSize.z)
                    let vf = max(s.volume_fade ?? 0.1, 0.02)
                    let ex = 1.0 - min(abs(rel.x) / (emitSize.x * 0.5), 1.0)
                    let ey = 1.0 - min(abs(rel.y) / (emitSize.y * 0.5), 1.0)
                    let ez = 1.0 - min(abs(rel.z) / (emitSize.z * 0.5), 1.0)
                    volFade = min(1.0, min(ex, min(ey, ez)) / vf)
                }
                pos = origin + rel * effectScale
            } else {
                // 2D viewport pixel space (e.g. petals_2d volume or hit_spark_2d burst at center)
                let isVolume = (emitShape == "volume")
                var p2 = isVolume
                    ? SIMD2<Float>(h3 * viewportSize.x, h4 * viewportSize.y)
                    : (viewportSize * 0.5)
                let v2 = SIMD2<Float>(velDir.x, velDir.y)
                p2 += v2 * dispDist
                if let grav = s.gravity {
                    p2.y += 0.5 * grav * age * age
                }
                if let sway = s.sway, sway > 0 {
                    let sr = (s.sway_rate?.minVal ?? 0.3) + ((s.sway_rate?.maxVal ?? 0.5) - (s.sway_rate?.minVal ?? 0.3)) * h1
                    p2.x += sin(elapsed * sr * 6.283 + h4 * 6.283) * sway
                    p2.y += cos(elapsed * sr * 6.283 + h5 * 6.283) * sway * 0.5
                }
                if isVolume {
                    p2.x = Self.wrapMod(p2.x, span: max(viewportSize.x, 1))
                    p2.y = Self.wrapMod(p2.y, span: max(viewportSize.y, 1))
                    let vf = max(s.volume_fade ?? 0.08, 0.02)
                    let ex = min(p2.x, viewportSize.x - p2.x) / max(viewportSize.x, 1)
                    let ey = min(p2.y, viewportSize.y - p2.y) / max(viewportSize.y, 1)
                    volFade = min(1.0, min(ex, ey) / vf)
                }
                pos = SIMD3<Float>(p2.x, p2.y, 0)
            }

            let baseSz = (s.size?.minVal ?? 0.04) + ((s.size?.maxVal ?? 0.06) - (s.size?.minVal ?? 0.04)) * h5
            let szMul = Self.samplePolyline(s.size_over_life, at: u, defaultVal: 1.0)
            let alphaMul = Self.samplePolyline(s.alpha_over_life, at: u, defaultVal: 1.0 - u)
            var flickerMul: Float = 1.0
            if let fl = s.flicker, fl > 0 {
                flickerMul = 1.0 - fl * (0.5 + 0.5 * sin(elapsed * (8.0 + h2 * 10.0) + h3 * 6.283))
            }
            let alpha = max(0, min(1, alphaMul * volFade * flickerMul * envelopeAlpha))
            if alpha < 0.005 { continue }

            var col = s.color.map { ManekiPaletteResolver.sampleGradient($0.stops, at: u, palette: palette) } ?? SIMD3<Float>(1, 1, 1)
            if let cr = s.color_random {
                let randCol = ManekiPaletteResolver.sampleGradient(cr.stops, at: h4, palette: palette)
                col = col * randCol
            }
            if let tintColor {
                // Palette entries are already tinted at spawn; this gently pulls literal
                // hex colors in the same direction without touching alpha.
                col = Self.tintedColor(col, tint: tintColor, amount: 0.22)
            }

            let aspect = (s.aspect?.minVal ?? 1.0) + ((s.aspect?.maxVal ?? 1.0) - (s.aspect?.minVal ?? 1.0)) * h3
            let spinDeg = (s.spin?.minVal ?? 0.0) + ((s.spin?.maxVal ?? 0.0) - (s.spin?.minVal ?? 0.0)) * h2
            let spinRad = h4 * 6.283 + (spinDeg * .pi / 180.0) * age
            let tumbleCos: Float = isTumble ? cos(spinRad * 1.15 + h5 * 6.283) : 1.0

            instances.append(ParticleInstance(
                centerAndSize: SIMD4<Float>(pos, baseSz * szMul * effectScale),
                colorAndAlpha: SIMD4<Float>(col * emissionVal, alpha),
                shapeParams: SIMD4<Float>(aspect, spinRad, tumbleCos, shapeCode),
                axisAndShade: SIMD4<Float>(0, 0, 0, shadeAmt)
            ))
        }

        guard !instances.isEmpty else { return }
        encoder.setRenderPipelineState(pipe)
        var u = ParticleUniforms(
            viewProjMatrix: viewProj,
            camRightAndIs2D: SIMD4<Float>(camRight, is3D ? 0.0 : 1.0),
            camUpAndPad: SIMD4<Float>(camUp, 0),
            viewportSizeAndPad: SIMD4<Float>(viewportSize.x, viewportSize.y, 0, 0)
        )
        instances.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            encoder.setVertexBytes(ptr, length: raw.count, index: 0)
        }
        encoder.setVertexBytes(&u, length: MemoryLayout<ParticleUniforms>.stride, index: 1)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: instances.count)
    }

    // MARK: - Procedural Meshes (Quad / Cylinder / Ring)

    private func makeQuadMesh(isXZPlane: Bool) -> ProceduralMesh? {
        let pos: [SIMD3<Float>]
        let norm: [SIMD3<Float>]
        if isXZPlane {
            pos = [
                SIMD3(-0.5, 0, -0.5), SIMD3(0.5, 0, -0.5), SIMD3(0.5, 0, 0.5),
                SIMD3(-0.5, 0, -0.5), SIMD3(0.5, 0, 0.5), SIMD3(-0.5, 0, 0.5),
            ]
            norm = Array(repeating: SIMD3<Float>(0, 1, 0), count: 6)
        } else {
            pos = [
                SIMD3(-0.5, -0.5, 0), SIMD3(0.5, -0.5, 0), SIMD3(0.5, 0.5, 0),
                SIMD3(-0.5, -0.5, 0), SIMD3(0.5, 0.5, 0), SIMD3(-0.5, 0.5, 0),
            ]
            norm = Array(repeating: SIMD3<Float>(0, 0, 1), count: 6)
        }
        let uvs: [SIMD2<Float>] = [
            SIMD2(0, 0), SIMD2(1, 0), SIMD2(1, 1),
            SIMD2(0, 0), SIMD2(1, 1), SIMD2(0, 1),
        ]
        return buildMeshBuffer(positions: pos, normals: norm, uvs: uvs)
    }

    private func makeShellMesh(spec: ManekiMeshSpec?) -> ProceduralMesh? {
        let shape = (spec?.shape ?? "cylinder").lowercased()
        let segs = max(12, min(spec?.segments ?? 40, 96))
        var pos: [SIMD3<Float>] = []
        var norm: [SIMD3<Float>] = []
        var uvs: [SIMD2<Float>] = []

        if shape == "ring" {
            let rIn = spec?.inner ?? 0.75
            let rOut = spec?.outer ?? 1.0
            for i in 0..<segs {
                let u0 = Float(i) / Float(segs)
                let u1 = Float(i + 1) / Float(segs)
                let a0 = u0 * 2.0 * .pi
                let a1 = u1 * 2.0 * .pi
                let p00 = SIMD3<Float>(cos(a0) * rIn, 0, sin(a0) * rIn)
                let p10 = SIMD3<Float>(cos(a1) * rIn, 0, sin(a1) * rIn)
                let p01 = SIMD3<Float>(cos(a0) * rOut, 0, sin(a0) * rOut)
                let p11 = SIMD3<Float>(cos(a1) * rOut, 0, sin(a1) * rOut)
                let n = SIMD3<Float>(0, 1, 0)
                pos.append(contentsOf: [p00, p10, p11, p00, p11, p01])
                norm.append(contentsOf: [n, n, n, n, n, n])
                uvs.append(contentsOf: [SIMD2(u0, 0), SIMD2(u1, 0), SIMD2(u1, 1), SIMD2(u0, 0), SIMD2(u1, 1), SIMD2(u0, 1)])
            }
        } else {
            let rBot = spec?.radius_bottom ?? spec?.radius ?? 0.5
            let rTop = spec?.radius_top ?? spec?.radius ?? rBot
            let h = spec?.height ?? 2.0
            for i in 0..<segs {
                let u0 = Float(i) / Float(segs)
                let u1 = Float(i + 1) / Float(segs)
                let a0 = u0 * 2.0 * .pi
                let a1 = u1 * 2.0 * .pi
                let n0 = SIMD3<Float>(cos(a0), 0, sin(a0))
                let n1 = SIMD3<Float>(cos(a1), 0, sin(a1))
                let p00 = SIMD3<Float>(n0.x * rBot, 0, n0.z * rBot)
                let p10 = SIMD3<Float>(n1.x * rBot, 0, n1.z * rBot)
                let p01 = SIMD3<Float>(n0.x * rTop, h, n0.z * rTop)
                let p11 = SIMD3<Float>(n1.x * rTop, h, n1.z * rTop)
                pos.append(contentsOf: [p00, p10, p11, p00, p11, p01])
                norm.append(contentsOf: [n0, n1, n1, n0, n1, n0])
                uvs.append(contentsOf: [SIMD2(u0, 0), SIMD2(u1, 0), SIMD2(u1, 1), SIMD2(u0, 0), SIMD2(u1, 1), SIMD2(u0, 1)])
            }
        }
        return buildMeshBuffer(positions: pos, normals: norm, uvs: uvs)
    }

    private func buildMeshBuffer(positions: [SIMD3<Float>], normals: [SIMD3<Float>], uvs: [SIMD2<Float>]) -> ProceduralMesh? {
        var packedPos: [Float] = []
        var packedNorm: [Float] = []
        var packedUV: [Float] = []
        packedPos.reserveCapacity(positions.count * 3)
        packedNorm.reserveCapacity(normals.count * 3)
        packedUV.reserveCapacity(uvs.count * 2)
        for p in positions { packedPos.append(contentsOf: [p.x, p.y, p.z]) }
        for n in normals { packedNorm.append(contentsOf: [n.x, n.y, n.z]) }
        for uv in uvs { packedUV.append(contentsOf: [uv.x, uv.y]) }

        guard let pb = device.makeBuffer(bytes: packedPos, length: packedPos.count * 4, options: .storageModeShared),
              let nb = device.makeBuffer(bytes: packedNorm, length: packedNorm.count * 4, options: .storageModeShared),
              let ub = device.makeBuffer(bytes: packedUV, length: packedUV.count * 4, options: .storageModeShared) else {
            return nil
        }
        return ProceduralMesh(posBuffer: pb, normBuffer: nb, uvBuffer: ub, vertexCount: positions.count)
    }

    // MARK: - Math Helpers

    private static func shapeCode(for s: ManekiLayerSpec) -> Float {
        if let meshShape = s.mesh?.shape.lowercased(), meshShape == "disc" { return 1.0 }
        switch (s.shape ?? "dot").lowercased() {
        case "disc": return 1.0
        case "spark": return 2.0
        case "diamond": return 3.0
        case "star": return 4.0
        default: return 0.0
        }
    }

    private static func hash01(_ x: UInt32) -> Float {
        var v = x
        v ^= v >> 17
        v &*= 0xed5ad4bb
        v ^= v >> 11
        v &*= 0xac4c1b51
        v ^= v >> 15
        v &*= 0x31848bab
        v ^= v >> 14
        return Float(v & 0x00FF_FFFF) / Float(0x0100_0000)
    }

    private static func samplePolyline(_ pts: [[Float]]?, at u: Float, defaultVal: Float) -> Float {
        guard let pts, !pts.isEmpty else { return defaultVal }
        if pts.count == 1 { return pts[0].count > 1 ? pts[0][1] : defaultVal }
        let t = min(max(u, 0), 1)
        if t <= pts[0][0] { return pts[0][1] }
        for i in 0..<(pts.count - 1) {
            let a = pts[i], b = pts[i + 1]
            if a.count >= 2, b.count >= 2, t <= b[0] {
                let f = (t - a[0]) / max(b[0] - a[0], 1e-5)
                return a[1] + (b[1] - a[1]) * f
            }
        }
        return pts.last!.count > 1 ? pts.last![1] : defaultVal
    }

    private static func wrapMod(_ x: Float, span: Float) -> Float {
        let r = x.truncatingRemainder(dividingBy: span)
        return r < 0 ? r + span : r
    }

    private static func wrapCentered(_ x: Float, span: Float) -> Float {
        let half = span * 0.5
        return wrapMod(x + half, span: span) - half
    }
}

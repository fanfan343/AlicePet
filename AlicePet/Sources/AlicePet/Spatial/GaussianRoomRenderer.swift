import Foundation
import Metal
import QuartzCore
import simd

/// Optional lazily-initialized 3D Gaussian Splatting (`.ply` / `.spz` / `.splat`) room renderer.
///
/// Architecture highlights:
/// - **Lazy**: Zero Metal pipelines or GPU buffers allocated until a 3DGS room is actually opened.
/// - **Single Source of Truth**: Fits floor plane, world camera, quadratic `groundSurface`, and 2D
///   `walkableGrid` directly from the `.ply`/`.spz` point cloud so any VRM stands squarely on the floor.
/// - **60 FPS Static + Smooth Parallax**: Renders 1x non-MSAA into cached MRT color (`bgra8Unorm`) +
///   alpha-weighted linear depth (`rgba16Float`) textures, runs 16-bit radix sort asynchronously on a
///   background queue, dynamically downscales during drag (~960px), and freezes the full-res bake
///   cache after 0.18s idle so static frames cost 0 3DGS draw calls and 0 CPU sorting while keeping
///   4x MSAA VRM + hardware occlusion + soft floor contact shadow.
@MainActor
final class GaussianRoomRenderer {
    /// Dedicated background worker owning reusable radix-sort scratch memory (0 allocs per sort).
    private final class RadixSortWorker: @unchecked Sendable {
        private var keys: [UInt16] = []
        private var tmpIdx: [UInt32] = []
        private var tmpKeys: [UInt16] = []

        func sortBackToFront(positions: [SIMD3<Float>], viewZRow: SIMD4<Float>, into outBuffer: MTLBuffer) {
            let n = positions.count
            guard n > 0 else { return }
            if keys.count != n {
                keys = [UInt16](repeating: 0, count: n)
                tmpIdx = [UInt32](repeating: 0, count: n)
                tmpKeys = [UInt16](repeating: 0, count: n)
            }
            var countsLo = [Int](repeating: 0, count: 256)
            var countsHi = [Int](repeating: 0, count: 256)

            let vx = viewZRow.x, vy = viewZRow.y, vz = viewZRow.z, vw = viewZRow.w
            positions.withUnsafeBufferPointer { posPtr in
                keys.withUnsafeMutableBufferPointer { keyPtr in
                    for i in 0..<n {
                        let p = posPtr[i]
                        let dist = -(vx * p.x + vy * p.y + vz * p.z + vw)
                        let k: UInt16
                        if dist <= 0.05 {
                            k = 65535
                        } else {
                            let norm = min(max(1.0 / (dist * 0.25 + 0.25), 0.0), 1.0)
                            k = UInt16(norm * 65534.0)
                        }
                        keyPtr[i] = k
                        countsLo[Int(k & 0xFF)] += 1
                        countsHi[Int(k >> 8)] += 1
                    }
                }
            }

            var offLo = [Int](repeating: 0, count: 256)
            var offHi = [Int](repeating: 0, count: 256)
            var sumLo = 0, sumHi = 0
            for b in 0..<256 {
                offLo[b] = sumLo; sumLo += countsLo[b]
                offHi[b] = sumHi; sumHi += countsHi[b]
            }

            keys.withUnsafeBufferPointer { keyPtr in
                tmpIdx.withUnsafeMutableBufferPointer { tmpIdxPtr in
                    tmpKeys.withUnsafeMutableBufferPointer { tmpKeyPtr in
                        for i in 0..<n {
                            let k = keyPtr[i]
                            let bucket = Int(k & 0xFF)
                            let dst = offLo[bucket]
                            offLo[bucket] = dst + 1
                            tmpIdxPtr[dst] = UInt32(i)
                            tmpKeyPtr[dst] = k
                        }
                    }
                }
            }

            let dstPtr = outBuffer.contents().assumingMemoryBound(to: UInt32.self)
            tmpKeys.withUnsafeBufferPointer { tmpKeyPtr in
                tmpIdx.withUnsafeBufferPointer { tmpIdxPtr in
                    for i in 0..<n {
                        let k = tmpKeyPtr[i]
                        let bucket = Int(k >> 8)
                        let dst = offHi[bucket]
                        offHi[bucket] = dst + 1
                        dstPtr[dst] = tmpIdxPtr[i]
                    }
                }
            }
        }
    }

    private let device: MTLDevice
    private let pipelineMRT: MTLRenderPipelineState
    private let sortQueue = DispatchQueue(label: "com.alicepet.3dgs.radixsort", qos: .userInteractive)
    private let sortWorker = RadixSortWorker()

    private var splatBuffer: MTLBuffer?
    private var indexBuffers: [MTLBuffer] = []
    private var activeIndexSlot: Int = 0
    private var sortGeneration: UInt64 = 0
    private var positionsCPU: [SIMD3<Float>] = []
    private var plyVerticalFovRad: Float?
    private var isPlyAligned: Bool = false

    private var lastSortedViewZ: SIMD4<Float> = .zero
    private var hasSortedOnce: Bool = false
    private var isSortInFlight: Bool = false
    private var pendingSortViewZ: SIMD4<Float>?
    private var loadGeneration: UInt64 = 0
    private var loadTask: Task<Void, Never>?

    // 1x non-MSAA MRT static bake cache
    private var cacheColorTex: MTLTexture?
    private var cacheDepthTex: MTLTexture?
    private var lastBakedView: matrix_float4x4 = matrix_float4x4(0)
    private var lastBakedProj: matrix_float4x4 = matrix_float4x4(0)
    private var lastBakedSortGen: UInt64 = 0
    private var lastBakedWasFullRes: Bool = false
    private var lastParallaxChangeTime: TimeInterval = 0

    private(set) var loadedURL: URL?
    private(set) var isLoading: Bool = false
    private(set) var splatCount: Int = 0
    var isEnabled: Bool = true
    var onStateChanged: (() -> Void)?
    var onGeometryAligned: ((SceneGeometryBuilder.BuiltGeometry, Float, [Float], Int, Int) -> Void)?

    /// Smooth camera parallax offset in camera local axes (right X, up Y, forward Z) in meters.
    var parallaxOffset: SIMD3<Float> = .zero {
        didSet {
            if parallaxOffset != oldValue {
                lastParallaxChangeTime = CACurrentMediaTime()
                lastBakedWasFullRes = false
            }
        }
    }

    /// Additive ParaPeek-style webcam head-tracked parallax offset in meters.
    var headParallaxOffset: SIMD3<Float> = .zero {
        didSet {
            if simd_length(headParallaxOffset - oldValue) > 0.0015 {
                lastParallaxChangeTime = CACurrentMediaTime()
                lastBakedWasFullRes = false
            }
        }
    }

    var hasLoadedSplats: Bool { splatBuffer != nil && splatCount > 0 && indexBuffers.count == 2 }
    var isActive: Bool { isEnabled && hasLoadedSplats }

    /// True while 3DGS is sorting, dragging, or awaiting its full-res static bake freeze.
    var needsHighRefreshRate: Bool {
        isActive && (isSortInFlight || !lastBakedWasFullRes || (CACurrentMediaTime() - lastParallaxChangeTime) < 0.35)
    }

    init(device: MTLDevice, colorFormat: MTLPixelFormat = .bgra8Unorm) throws {
        self.device = device
        let library = try device.makeLibrary(source: Self.metalSource, options: nil)
        guard let vs = library.makeFunction(name: "gs_splat_vs"),
              let fs = library.makeFunction(name: "gs_splat_mrt_fs") else {
            throw NSError(
                domain: "AlicePet.3DGS",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Failed to compile 3DGS Metal shaders"]
            )
        }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vs
        desc.fragmentFunction = fs
        desc.rasterSampleCount = 1
        desc.depthAttachmentPixelFormat = .invalid

        // Attachment 0: premultiplied sRGB color
        let c0 = desc.colorAttachments[0]!
        c0.pixelFormat = colorFormat
        c0.isBlendingEnabled = true
        c0.sourceRGBBlendFactor = .one
        c0.destinationRGBBlendFactor = .oneMinusSourceAlpha
        c0.sourceAlphaBlendFactor = .one
        c0.destinationAlphaBlendFactor = .oneMinusSourceAlpha

        // Attachment 1: alpha-weighted linear depth (RGBA16Float supports hardware blending on Apple M1+)
        let c1 = desc.colorAttachments[1]!
        c1.pixelFormat = .rgba16Float
        c1.isBlendingEnabled = true
        c1.sourceRGBBlendFactor = .one
        c1.destinationRGBBlendFactor = .oneMinusSourceAlpha
        c1.sourceAlphaBlendFactor = .one
        c1.destinationAlphaBlendFactor = .oneMinusSourceAlpha

        self.pipelineMRT = try device.makeRenderPipelineState(descriptor: desc)
    }

    func resetParallax() {
        parallaxOffset = .zero
    }

    func nudgeParallax(deltaX: Float, deltaY: Float) {
        let scale: Float = 0.0018
        parallaxOffset.x = min(max(parallaxOffset.x - deltaX * scale, -0.38), 0.38)
        parallaxOffset.y = min(max(parallaxOffset.y + deltaY * scale, -0.22), 0.22)
    }

    func invalidateCache() {
        lastBakedSortGen = 0
        lastBakedWasFullRes = false
    }

    func unload() {
        loadGeneration &+= 1
        loadTask?.cancel()
        loadTask = nil
        splatBuffer = nil
        indexBuffers.removeAll(keepingCapacity: false)
        positionsCPU.removeAll(keepingCapacity: false)
        cacheColorTex = nil
        cacheDepthTex = nil
        splatCount = 0
        hasSortedOnce = false
        isSortInFlight = false
        pendingSortViewZ = nil
        sortGeneration = 0
        lastBakedSortGen = 0
        lastBakedWasFullRes = false
        isPlyAligned = false
        loadedURL = nil
        isLoading = false
        parallaxOffset = .zero
    }

    func loadAsync(
        from url: URL,
        fallbackAspect: Float = 16.0 / 9.0,
        fallbackFovYDegrees: Float = 40.0,
        onLoaded: (@MainActor () -> Void)? = nil
    ) {
        unload()
        let gen = loadGeneration
        isLoading = true
        loadedURL = url
        AppLogger.shared.info("3DGS", "Loading Gaussian splats from '\(url.lastPathComponent)'...")
        let dev = self.device

        loadTask = Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let payload = try await Self.loadSplatsToMetal(
                    url: url,
                    device: dev,
                    fallbackAspect: fallbackAspect,
                    fallbackFovYDegrees: fallbackFovYDegrees
                )
                guard !Task.isCancelled else { return }
                await MainActor.run {
                    guard let self, self.loadGeneration == gen else { return }
                    self.applyLoadedPayload(payload, url: url)
                    onLoaded?()
                    self.onStateChanged?()
                }
            } catch {
                guard !Task.isCancelled else { return }
                await MainActor.run {
                    guard let self, self.loadGeneration == gen else { return }
                    self.isLoading = false
                    self.loadedURL = nil
                    AppLogger.shared.error("3DGS", "Failed to load '\(url.lastPathComponent)': \(error)")
                    self.onStateChanged?()
                }
            }
        }
    }

    func loadAndWait(
        from url: URL,
        fallbackAspect: Float = 16.0 / 9.0,
        fallbackFovYDegrees: Float = 40.0
    ) async throws {
        unload()
        isLoading = true
        loadedURL = url
        let payload = try await Self.loadSplatsToMetal(
            url: url,
            device: device,
            fallbackAspect: fallbackAspect,
            fallbackFovYDegrees: fallbackFovYDegrees
        )
        applyLoadedPayload(payload, url: url)
        onStateChanged?()
    }

    private func applyLoadedPayload(_ payload: LoadedPayload, url: URL) {
        self.splatBuffer = payload.splatBuffer
        self.indexBuffers = [payload.indexBufferA, payload.indexBufferB]
        self.activeIndexSlot = 0
        self.positionsCPU = payload.positions
        self.splatCount = payload.count
        self.plyVerticalFovRad = payload.plyVerticalFovRad
        self.hasSortedOnce = false
        self.sortGeneration = 0
        self.lastBakedSortGen = 0
        self.lastBakedWasFullRes = false
        self.isLoading = false

        if let geom = payload.alignedGeometry, let fovYDeg = payload.alignedFovYDegrees {
            self.isPlyAligned = true
            AppLogger.shared.info(
                "3DGS",
                String(
                    format: "Ready (%d Gaussians from '%@'): PLY-aligned fovY=%.1f° camH=%.2fm walkable=%d cells floorInliers=%d",
                    payload.count, url.lastPathComponent, fovYDeg, geom.camPos.y, geom.walkableCells, geom.floorInliers
                )
            )
            onGeometryAligned?(
                geom,
                fovYDeg,
                payload.alignedDepthMeters,
                payload.alignedDepthSize.width,
                payload.alignedDepthSize.height
            )
        } else {
            self.isPlyAligned = false
            AppLogger.shared.info("3DGS", "Ready: \(payload.count) Gaussians from '\(url.lastPathComponent)'")
        }
    }

    func parallaxCameraPose(baseConfig cfg: PictureWorldSceneConfig) -> (eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) {
        let baseEye = cfg.camPos
        let fwd = simd_normalize(cfg.camTarget - baseEye)
        let right = simd_normalize(simd_cross(fwd, cfg.camUp))
        let up = simd_normalize(simd_cross(right, fwd))
        let total = SIMD3<Float>(
            max(-0.48, min(0.48, parallaxOffset.x + headParallaxOffset.x)),
            max(-0.28, min(0.28, parallaxOffset.y + headParallaxOffset.y)),
            max(-0.35, min(0.45, parallaxOffset.z + headParallaxOffset.z))
        )
        let eye = baseEye + right * total.x + up * total.y + fwd * total.z
        let target = baseEye + fwd * 3.6
        return (eye, target, up)
    }

    /// Maps OpenCV camera coordinates (`+X right, +Y down, +Z forward`) into AlicePet Picture-World space.
    /// When the room camera was fitted directly from the `.ply` point cloud (`isPlyAligned == true`),
    /// `scale == 1.0` gives millimeter-exact floor grounding with zero distortion.
    func worldFromOpenCVMatrix(baseConfig cfg: PictureWorldSceneConfig) -> matrix_float4x4 {
        let baseEye = cfg.camPos
        let fwd = simd_normalize(cfg.camTarget - baseEye)
        let right = simd_normalize(simd_cross(fwd, cfg.camUp))
        let up = simd_normalize(simd_cross(right, fwd))
        var scale: Float = 1.0
        if !isPlyAligned, let plyFovY = plyVerticalFovRad, plyFovY > 0.1 {
            let sceneTan = tan((cfg.fovYDegrees * .pi / 180.0) * 0.5)
            let plyTan = tan(plyFovY * 0.5)
            scale = min(max(sceneTan / max(plyTan, 1e-4), 0.75), 1.35)
        }
        var m = matrix_identity_float4x4
        m.columns.0 = SIMD4<Float>(right * scale, 0)
        m.columns.1 = SIMD4<Float>(-up * scale, 0)
        m.columns.2 = SIMD4<Float>(fwd * scale, 0)
        m.columns.3 = SIMD4<Float>(baseEye, 1)
        return m
    }

    /// Returns cached 1x non-MSAA `(colorTexture, depthAccumTexture)` for the current parallax view.
    /// Static frames return immediately with ZERO GPU draw calls and ZERO CPU sorting (60 FPS).
    func ensureBakedTextures(
        commandBuffer: MTLCommandBuffer,
        targetSize: (width: Int, height: Int),
        projectionMatrix: matrix_float4x4,
        worldViewMatrix: matrix_float4x4,
        baseConfig: PictureWorldSceneConfig,
        synchronous: Bool = false
    ) -> (color: MTLTexture, depthAccum: MTLTexture)? {
        guard isActive, let splatBuffer, indexBuffers.count == 2, splatCount > 0 else { return nil }

        let splatView = worldViewMatrix * worldFromOpenCVMatrix(baseConfig: baseConfig)
        let viewZRow = SIMD4<Float>(splatView.columns.0.z, splatView.columns.1.z, splatView.columns.2.z, splatView.columns.3.z)

        if !hasSortedOnce || synchronous {
            if !hasSortedOnce || simd_length(viewZRow - lastSortedViewZ) > 0.004 {
                sortWorker.sortBackToFront(positions: positionsCPU, viewZRow: viewZRow, into: indexBuffers[activeIndexSlot])
                lastSortedViewZ = viewZRow
                hasSortedOnce = true
                sortGeneration &+= 1
            }
        } else if simd_length(viewZRow - lastSortedViewZ) > 0.004 {
            scheduleAsyncSort(viewZRow: viewZRow)
        }

        let now = CACurrentMediaTime()
        let isDragging = !synchronous && (now - lastParallaxChangeTime < 0.18)
        let maxBakeDim = isDragging ? 960 : 1440
        let maxTarget = max(targetSize.width, targetSize.height)
        let downscale = maxTarget > maxBakeDim ? (Float(maxBakeDim) / Float(maxTarget)) : 1.0
        let bakeW = max(160, Int((Float(targetSize.width) * downscale).rounded()))
        let bakeH = max(120, Int((Float(targetSize.height) * downscale).rounded()))

        let sizeMatches = cacheColorTex?.width == bakeW && cacheColorTex?.height == bakeH
        let viewMatches = matricesNearlyEqual(splatView, lastBakedView) && matricesNearlyEqual(projectionMatrix, lastBakedProj)
        let sortMatches = (sortGeneration == lastBakedSortGen)
        let resMatches = (!isDragging && lastBakedWasFullRes) || isDragging

        if sizeMatches && viewMatches && sortMatches && resMatches,
           let cTex = cacheColorTex, let dTex = cacheDepthTex {
            return (cTex, dTex)
        }

        guard let (cTex, dTex) = ensureCacheTextures(width: bakeW, height: bakeH) else { return nil }

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = cTex
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

        rpd.colorAttachments[1].texture = dTex
        rpd.colorAttachments[1].loadAction = .clear
        rpd.colorAttachments[1].storeAction = .store
        rpd.colorAttachments[1].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else { return nil }
        let w = Float(bakeW)
        let h = Float(bakeH)
        var uniforms = Uniforms(
            view: splatView,
            projection: projectionMatrix,
            screenSize: SIMD2<Float>(w, h),
            focal: SIMD2<Float>(w * projectionMatrix.columns.0.x * 0.5, h * projectionMatrix.columns.1.y * 0.5),
            clipParams: SIMD2<Float>(baseConfig.nearZ, baseConfig.farZ)
        )

        encoder.setRenderPipelineState(pipelineMRT)
        encoder.setVertexBuffer(splatBuffer, offset: 0, index: 0)
        encoder.setVertexBuffer(indexBuffers[activeIndexSlot], offset: 0, index: 1)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 2)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: splatCount)
        encoder.endEncoding()

        lastBakedView = splatView
        lastBakedProj = projectionMatrix
        lastBakedSortGen = sortGeneration
        lastBakedWasFullRes = !isDragging
        return (cTex, dTex)
    }

    // MARK: - Async Background Radix Sort & Cache Allocation

    private struct UncheckedBufferBox: @unchecked Sendable {
        let buffer: MTLBuffer
    }

    private func scheduleAsyncSort(viewZRow: SIMD4<Float>) {
        if isSortInFlight {
            pendingSortViewZ = viewZRow
            return
        }
        guard indexBuffers.count == 2 else { return }
        let inactiveSlot = 1 - activeIndexSlot
        let targetBox = UncheckedBufferBox(buffer: indexBuffers[inactiveSlot])
        let positions = self.positionsCPU
        let gen = self.loadGeneration
        let worker = self.sortWorker
        isSortInFlight = true
        lastSortedViewZ = viewZRow

        sortQueue.async { [weak self] in
            worker.sortBackToFront(positions: positions, viewZRow: viewZRow, into: targetBox.buffer)
            DispatchQueue.main.async {
                guard let self, self.loadGeneration == gen else { return }
                self.activeIndexSlot = inactiveSlot
                self.sortGeneration &+= 1
                self.isSortInFlight = false
                if let next = self.pendingSortViewZ {
                    self.pendingSortViewZ = nil
                    if simd_length(next - self.lastSortedViewZ) > 0.004 {
                        self.scheduleAsyncSort(viewZRow: next)
                    }
                }
            }
        }
    }

    private func ensureCacheTextures(width: Int, height: Int) -> (MTLTexture, MTLTexture)? {
        if let c = cacheColorTex, let d = cacheDepthTex, c.width == width, c.height == height {
            return (c, d)
        }
        let cDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false
        )
        cDesc.usage = [.renderTarget, .shaderRead]
        cDesc.storageMode = .private

        let dDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false
        )
        dDesc.usage = [.renderTarget, .shaderRead]
        dDesc.storageMode = .private

        guard let cTex = device.makeTexture(descriptor: cDesc),
              let dTex = device.makeTexture(descriptor: dDesc) else {
            return nil
        }
        cacheColorTex = cTex
        cacheDepthTex = dTex
        return (cTex, dTex)
    }

    private func matricesNearlyEqual(_ a: matrix_float4x4, _ b: matrix_float4x4) -> Bool {
        let eps: Float = 1e-5
        return simd_length_squared(a.columns.0 - b.columns.0) < eps
            && simd_length_squared(a.columns.1 - b.columns.1) < eps
            && simd_length_squared(a.columns.2 - b.columns.2) < eps
            && simd_length_squared(a.columns.3 - b.columns.3) < eps
    }
}

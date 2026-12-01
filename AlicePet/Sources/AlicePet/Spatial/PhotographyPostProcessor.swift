import Foundation
import Metal
import simd

/// Lazily-initialized native Metal photography & anime NPR post-processing compositor.
///
/// Architectural guarantees:
/// - **Zero idle overhead**: When `preset == .off` and `activeLUTURL == nil`, releases all offscreen
///   textures and lets `PetController` render directly to `MTKView` (0 extra GPU/VRAM).
/// - **Mode 1 & Mode 2 unified**: Uses `.bgra8Unorm` offscreen MSAA/resolve targets matching `VRMRenderer`,
///   plus a readable `depth32Float` attachment resolved to `r32Float` for Depth-based Rim Light,
///   Light Wrap (Mode 2 character matte), and Dynamic Aperture Z-Depth Bokeh.
/// - **Premultiplied Alpha safe**: Preserves crisp transparent edges for Mode 1 desktop pet windows.
@MainActor
final class PhotographyPostProcessor {
    struct FrameContext {
        var hasOpaqueBackground: Bool
        var nearZ: Float
        var farZ: Float
        /// World-space distance (meters) from camera to avatar head (locks DoF focus plane).
        var focusDepthMeters: Float
        /// Normalized close-up factor `[0..1]`: 0 at full-body distance, 1 when zoomed near the face.
        var closeUpFactor: Float
        /// Normalized upward-tilt (low-angle) factor `[0..1]`: 0 level/down, 1 looking upward.
        var lowAngleFactor: Float
        /// Screen-space key light direction (XY normalized) for anime depth rim light.
        var keyLightDir2D: SIMD2<Float>
        var elapsedTime: Float
        /// Optional V1 Model-coupled full-body rim aura (xyz=RGB color, w=effective strength 0..1.5).
        var modelAuraColorAndStrength: SIMD4<Float> = .zero
    }

    struct CompositeUniforms {
        var bloomIntensity: Float
        var bloomThreshold: Float
        var depthRimStrength: Float
        var lightWrapStrength: Float
        var dofStrength: Float
        var warmGoldStreakStrength: Float
        var lowAngleFlareStrength: Float
        var grainStrength: Float
        var vignetteStrength: Float
        var warmth: Float
        var agxBlend: Float
        var hasLUT: Float
        var nearZ: Float
        var farZ: Float
        var focusDepth: Float
        var closeUpFactor: Float
        var lowAngleFactor: Float
        var hasOpaqueBg: Float
        var elapsedTime: Float
        var _pad0: Float
        var keyLightDir2D: SIMD2<Float>
        var texelSize: SIMD2<Float>
        var modelAuraColorAndStrength: SIMD4<Float>
    }

    struct BloomUniforms {
        var texelSize: SIMD2<Float>
        var threshold: Float
        var isFirstPass: Float
    }

    private let device: MTLDevice
    private let colorFormat: MTLPixelFormat
    private let resolveDepthMSAAPipeline: MTLRenderPipelineState
    private let resolveDepthSinglePipeline: MTLRenderPipelineState
    private let bloomDownPipeline: MTLRenderPipelineState
    private let bloomUpPipeline: MTLRenderPipelineState
    private let compositePipeline: MTLRenderPipelineState
    private let linearSampler: MTLSamplerState
    private let nearestSampler: MTLSamplerState
    private let dummyLUT3D: MTLTexture
    private let dummySceneDepth: MTLTexture

    // Lazily allocated offscreen targets (nil when preset == .off && activeLUTURL == nil)
    private var offscreenWidth: Int = 0
    private var offscreenHeight: Int = 0
    private var offscreenSampleCount: Int = 0
    private var msaaColorTex: MTLTexture?
    private var resolvedColorTex: MTLTexture?
    private var msaaDepthTex: MTLTexture?
    private var resolvedDepthTex: MTLTexture?
    private var sceneDepthTex: MTLTexture?
    private var bloomMipA: MTLTexture?
    private var bloomMipB: MTLTexture?
    private var activeLUTTexture: MTLTexture?

    var preset: PhotographyPreset = .off {
        didSet {
            if !isActive {
                releaseOffscreenResources()
            }
        }
    }

    var rimAuraLease = ModelRimAuraLease()

    private(set) var activeLUTURL: URL?

    var isActive: Bool {
        preset != .off || activeLUTURL != nil || rimAuraLease.isActive
    }

    func advanceAura(dt: TimeInterval) {
        let wasActive = isActive
        rimAuraLease.advance(dt: dt)
        if wasActive && !isActive {
            releaseOffscreenResources()
        }
    }

    init(device: MTLDevice, colorFormat: MTLPixelFormat = .bgra8Unorm) throws {
        self.device = device
        self.colorFormat = colorFormat

        let library = try device.makeLibrary(source: Self.metalSource, options: nil)
        guard let vs = library.makeFunction(name: "pp_fullscreen_vs"),
              let fsDepthMS = library.makeFunction(name: "pp_resolve_depth_msaa_fs"),
              let fsDepthSingle = library.makeFunction(name: "pp_resolve_depth_single_fs"),
              let fsBloomDown = library.makeFunction(name: "pp_bloom_down_fs"),
              let fsBloomUp = library.makeFunction(name: "pp_bloom_up_fs"),
              let fsComp = library.makeFunction(name: "pp_composite_fs") else {
            throw NSError(
                domain: "AlicePet.Photography",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Failed to compile Photography Metal shaders"]
            )
        }

        func makePipe(fragment: MTLFunction, format: MTLPixelFormat) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = vs
            d.fragmentFunction = fragment
            d.colorAttachments[0].pixelFormat = format
            return try device.makeRenderPipelineState(descriptor: d)
        }

        self.resolveDepthMSAAPipeline = try makePipe(fragment: fsDepthMS, format: .r32Float)
        self.resolveDepthSinglePipeline = try makePipe(fragment: fsDepthSingle, format: .r32Float)
        self.bloomDownPipeline = try makePipe(fragment: fsBloomDown, format: .rgba16Float)
        self.bloomUpPipeline = try makePipe(fragment: fsBloomUp, format: .rgba16Float)
        self.compositePipeline = try makePipe(fragment: fsComp, format: colorFormat)

        let linDesc = MTLSamplerDescriptor()
        linDesc.minFilter = .linear
        linDesc.magFilter = .linear
        linDesc.sAddressMode = .clampToEdge
        linDesc.tAddressMode = .clampToEdge
        linDesc.rAddressMode = .clampToEdge
        guard let linSamp = device.makeSamplerState(descriptor: linDesc) else {
            throw NSError(domain: "AlicePet.Photography", code: 2, userInfo: nil)
        }
        self.linearSampler = linSamp

        let nearDesc = MTLSamplerDescriptor()
        nearDesc.minFilter = .nearest
        nearDesc.magFilter = .nearest
        nearDesc.sAddressMode = .clampToEdge
        nearDesc.tAddressMode = .clampToEdge
        guard let nearSamp = device.makeSamplerState(descriptor: nearDesc) else {
            throw NSError(domain: "AlicePet.Photography", code: 3, userInfo: nil)
        }
        self.nearestSampler = nearSamp

        self.dummyLUT3D = try Self.makeIdentityLUT3D(device: device)
        self.dummySceneDepth = try Self.makeDummyDepthTexture(device: device)
    }

    @discardableResult
    func loadCustomLUT(url: URL?) -> Bool {
        guard let url else {
            activeLUTURL = nil
            activeLUTTexture = nil
            if !isActive { releaseOffscreenResources() }
            return true
        }
        guard let tex = CubeLUTLoader.loadMetalTexture(from: url, device: device) else {
            AppLogger.shared.error("LookDev", "Failed to parse .cube LUT at \(url.path)")
            return false
        }
        activeLUTURL = url
        activeLUTTexture = tex
        AppLogger.shared.info("LookDev", "Loaded 3D .cube LUT '\(url.lastPathComponent)' (\(tex.width)x\(tex.height)x\(tex.depth))")
        return true
    }

    func releaseOffscreenResources() {
        msaaColorTex = nil
        resolvedColorTex = nil
        msaaDepthTex = nil
        resolvedDepthTex = nil
        sceneDepthTex = nil
        bloomMipA = nil
        bloomMipB = nil
        offscreenWidth = 0
        offscreenHeight = 0
        offscreenSampleCount = 0
    }

    /// Allocates/reuses offscreen targets matching the view size and returns a `MTLRenderPassDescriptor`
    /// that `PictureWorldRenderer`, `VRMRenderer`, and `PropSceneRenderer` render into cleanly.
    func makeOffscreenRenderPassDescriptor(
        width: Int,
        height: Int,
        sampleCount: Int
    ) -> MTLRenderPassDescriptor? {
        guard isActive, width > 0, height > 0 else { return nil }
        ensureOffscreenTextures(width: width, height: height, sampleCount: sampleCount)
        guard let colorTarget = (sampleCount > 1) ? msaaColorTex : resolvedColorTex,
              let depthTarget = msaaDepthTex else {
            return nil
        }

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = colorTarget
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        if sampleCount > 1, let resolved = resolvedColorTex {
            rpd.colorAttachments[0].resolveTexture = resolved
            rpd.colorAttachments[0].storeAction = .storeAndMultisampleResolve
        } else {
            rpd.colorAttachments[0].storeAction = .store
        }

        rpd.depthAttachment.texture = depthTarget
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.clearDepth = 1.0
        rpd.depthAttachment.storeAction = .store
        return rpd
    }

    /// Snapshots the Picture-World background depth before `VRMRenderer` draws, giving a pixel-exact
    /// character matte (`jointDepth < sceneDepth`) for Light Wrap in both 2D Depth and 3DGS rooms.
    func captureBackgroundDepth(commandBuffer: MTLCommandBuffer) {
        guard isActive, let srcDepth = msaaDepthTex, let dstSceneDepth = sceneDepthTex else { return }
        encodeDepthResolve(commandBuffer: commandBuffer, srcDepth: srcDepth, dstDepth: dstSceneDepth)
    }

    /// Runs Depth Resolve → Dual-Kawase Pro-Mist Bloom → Final Photography/NPR Composite into `destinationDescriptor`.
    func encodePostProcess(
        commandBuffer: MTLCommandBuffer,
        destinationDescriptor: MTLRenderPassDescriptor,
        context: FrameContext
    ) {
        guard isActive,
              let colorTex = resolvedColorTex,
              let srcDepth = msaaDepthTex,
              let jointDepthTex = resolvedDepthTex,
              let bloomA = bloomMipA,
              let bloomB = bloomMipB else {
            return
        }

        // 1. Resolve joint (background + character + props) depth to single-sample r32Float
        encodeDepthResolve(commandBuffer: commandBuffer, srcDepth: srcDepth, dstDepth: jointDepthTex)

        let params = preset.params

        // 2. Dual-Kawase Pro-Mist Bloom (half-res -> quarter-res -> half-res)
        if params.bloomIntensity > 0.001 || params.lightWrapStrength > 0.001 || params.warmGoldStreakStrength > 0.001 {
            encodeBloomPass(
                commandBuffer: commandBuffer,
                pipeline: bloomDownPipeline,
                src: colorTex,
                dst: bloomA,
                threshold: params.bloomThreshold,
                isFirstPass: true
            )
            encodeBloomPass(
                commandBuffer: commandBuffer,
                pipeline: bloomDownPipeline,
                src: bloomA,
                dst: bloomB,
                threshold: 0.0,
                isFirstPass: false
            )
            encodeBloomPass(
                commandBuffer: commandBuffer,
                pipeline: bloomUpPipeline,
                src: bloomB,
                dst: bloomA,
                threshold: 0.0,
                isFirstPass: false
            )
        }

        // 3. Final Photography + NPR Composite Pass straight into destination drawable
        destinationDescriptor.colorAttachments[0].loadAction = .clear
        destinationDescriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        // Destination drawable may be MSAA (MTKView sampleCount=4) or single-sample; draw fullscreen directly
        // Note: destinationDescriptor.colorAttachments[0].texture could be MSAA if MTKView has sampleCount=4!
        // To keep single-sample composite crisp & fast, caller passes a single-sample descriptor targeting
        // drawable.texture (or resolveTexture) directly!
        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: destinationDescriptor) else { return }
        enc.setRenderPipelineState(compositePipeline)
        enc.setFragmentTexture(colorTex, index: 0)
        enc.setFragmentTexture(jointDepthTex, index: 1)
        enc.setFragmentTexture(context.hasOpaqueBackground ? (sceneDepthTex ?? dummySceneDepth) : dummySceneDepth, index: 2)
        enc.setFragmentTexture(bloomA, index: 3)
        enc.setFragmentTexture(activeLUTTexture ?? dummyLUT3D, index: 4)
        enc.setFragmentSamplerState(linearSampler, index: 0)
        enc.setFragmentSamplerState(nearestSampler, index: 1)

        var u = CompositeUniforms(
            bloomIntensity: params.bloomIntensity,
            bloomThreshold: params.bloomThreshold,
            depthRimStrength: params.depthRimStrength,
            lightWrapStrength: context.hasOpaqueBackground ? params.lightWrapStrength : 0.0,
            dofStrength: params.dofStrength,
            warmGoldStreakStrength: params.warmGoldStreakStrength,
            lowAngleFlareStrength: params.lowAngleFlareStrength,
            grainStrength: params.grainStrength,
            vignetteStrength: params.vignetteStrength,
            warmth: params.warmth,
            agxBlend: params.agxBlend,
            hasLUT: activeLUTTexture != nil ? 1.0 : 0.0,
            nearZ: context.nearZ,
            farZ: context.farZ,
            focusDepth: max(context.focusDepthMeters, 0.25),
            closeUpFactor: context.closeUpFactor,
            lowAngleFactor: context.lowAngleFactor,
            hasOpaqueBg: context.hasOpaqueBackground ? 1.0 : 0.0,
            elapsedTime: context.elapsedTime,
            _pad0: 0,
            keyLightDir2D: context.keyLightDir2D,
            texelSize: SIMD2<Float>(1.0 / Float(max(colorTex.width, 1)), 1.0 / Float(max(colorTex.height, 1))),
            modelAuraColorAndStrength: context.modelAuraColorAndStrength
        )
        enc.setFragmentBytes(&u, length: MemoryLayout<CompositeUniforms>.stride, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    // MARK: - Private Pass Helpers

    private func encodeDepthResolve(commandBuffer: MTLCommandBuffer, srcDepth: MTLTexture, dstDepth: MTLTexture) {
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = dstDepth
        rpd.colorAttachments[0].loadAction = .dontCare
        rpd.colorAttachments[0].storeAction = .store
        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else { return }
        enc.setRenderPipelineState(srcDepth.sampleCount > 1 ? resolveDepthMSAAPipeline : resolveDepthSinglePipeline)
        enc.setFragmentTexture(srcDepth, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    private func encodeBloomPass(
        commandBuffer: MTLCommandBuffer,
        pipeline: MTLRenderPipelineState,
        src: MTLTexture,
        dst: MTLTexture,
        threshold: Float,
        isFirstPass: Bool
    ) {
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = dst
        rpd.colorAttachments[0].loadAction = .dontCare
        rpd.colorAttachments[0].storeAction = .store
        guard let enc = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else { return }
        enc.setRenderPipelineState(pipeline)
        enc.setFragmentTexture(src, index: 0)
        enc.setFragmentSamplerState(linearSampler, index: 0)
        var u = BloomUniforms(
            texelSize: SIMD2<Float>(1.0 / Float(max(src.width, 1)), 1.0 / Float(max(src.height, 1))),
            threshold: threshold,
            isFirstPass: isFirstPass ? 1.0 : 0.0
        )
        enc.setFragmentBytes(&u, length: MemoryLayout<BloomUniforms>.stride, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    private func ensureOffscreenTextures(width: Int, height: Int, sampleCount: Int) {
        if offscreenWidth == width && offscreenHeight == height && offscreenSampleCount == sampleCount,
           resolvedColorTex != nil, msaaDepthTex != nil {
            return
        }

        let resColorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: colorFormat, width: width, height: height, mipmapped: false
        )
        resColorDesc.usage = [.renderTarget, .shaderRead]
        resColorDesc.storageMode = .private
        resolvedColorTex = device.makeTexture(descriptor: resColorDesc)

        if sampleCount > 1 {
            let msColorDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: colorFormat, width: width, height: height, mipmapped: false
            )
            msColorDesc.textureType = .type2DMultisample
            msColorDesc.sampleCount = sampleCount
            msColorDesc.usage = [.renderTarget]
            msColorDesc.storageMode = .private
            msaaColorTex = device.makeTexture(descriptor: msColorDesc)
        } else {
            msaaColorTex = nil
        }

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: width, height: height, mipmapped: false
        )
        if sampleCount > 1 {
            depthDesc.textureType = .type2DMultisample
            depthDesc.sampleCount = sampleCount
        }
        depthDesc.usage = [.renderTarget, .shaderRead]
        depthDesc.storageMode = .private
        msaaDepthTex = device.makeTexture(descriptor: depthDesc)

        let r32Desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: width, height: height, mipmapped: false
        )
        r32Desc.usage = [.renderTarget, .shaderRead]
        r32Desc.storageMode = .private
        resolvedDepthTex = device.makeTexture(descriptor: r32Desc)
        sceneDepthTex = device.makeTexture(descriptor: r32Desc)

        let halfW = max(16, width / 2)
        let halfH = max(16, height / 2)
        let qtrW = max(8, width / 4)
        let qtrH = max(8, height / 4)

        let bADesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: halfW, height: halfH, mipmapped: false
        )
        bADesc.usage = [.renderTarget, .shaderRead]
        bADesc.storageMode = .private
        bloomMipA = device.makeTexture(descriptor: bADesc)

        let bBDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: qtrW, height: qtrH, mipmapped: false
        )
        bBDesc.usage = [.renderTarget, .shaderRead]
        bBDesc.storageMode = .private
        bloomMipB = device.makeTexture(descriptor: bBDesc)

        offscreenWidth = width
        offscreenHeight = height
        offscreenSampleCount = sampleCount
    }

    private static func makeIdentityLUT3D(device: MTLDevice) throws -> MTLTexture {
        let desc = MTLTextureDescriptor()
        desc.textureType = .type3D
        desc.pixelFormat = .rgba32Float
        desc.width = 2
        desc.height = 2
        desc.depth = 2
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw NSError(domain: "AlicePet.Photography", code: 4, userInfo: nil)
        }
        var data: [Float] = []
        for b in 0..<2 {
            for g in 0..<2 {
                for r in 0..<2 {
                    data.append(contentsOf: [Float(r), Float(g), Float(b), 1.0])
                }
            }
        }
        data.withUnsafeBytes { raw in
            tex.replace(
                region: MTLRegionMake3D(0, 0, 0, 2, 2, 2),
                mipmapLevel: 0,
                slice: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: 2 * 4 * MemoryLayout<Float>.stride,
                bytesPerImage: 4 * 4 * MemoryLayout<Float>.stride
            )
        }
        return tex
    }

    private static func makeDummyDepthTexture(device: MTLDevice) throws -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw NSError(domain: "AlicePet.Photography", code: 5, userInfo: nil)
        }
        var one: Float = 1.0
        tex.replace(
            region: MTLRegionMake2D(0, 0, 1, 1),
            mipmapLevel: 0,
            withBytes: &one,
            bytesPerRow: MemoryLayout<Float>.stride
        )
        return tex
    }
}

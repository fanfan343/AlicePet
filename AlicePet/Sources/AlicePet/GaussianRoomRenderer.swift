import Foundation
import Metal
import SplatIO
import simd

/// Optional on-demand 3D Gaussian Splatting (`.ply` / `.spz` / `.splat`) room renderer.
/// Reuses `scier/MetalSplatter`'s `SplatIO` parser for all standard 3DGS formats, compiles its
/// Metal EWA splatting shader at runtime (no offline Xcode MetalToolchain required), uses a
/// ~12ms 16-bit radix sort on parallax movement (0ms when static), and renders AFTER `VRMRenderer`
/// with `depthCompare = .less` + `depthWrite = false` for exact soft-edge mutual occlusion
/// between Alice's 3D VRM mesh and foreground/background 3DGS furniture.
@MainActor
final class GaussianRoomRenderer {
    private struct GPUSplat {
        var posOpacity: SIMD4<Float> // xyz (OpenCV cam space), opacity
        var colorPad: SIMD4<Float>   // sRGB rgb, 0
        var covA: SIMD4<Float>       // c00, c01, c02, c11
        var covB: SIMD4<Float>       // c12, c22, 0, 0
    }

    private struct Uniforms {
        var view: matrix_float4x4
        var projection: matrix_float4x4
        var screenSize: SIMD2<Float>
        var focal: SIMD2<Float>
    }

    private let device: MTLDevice
    private let pipelineMSAA: MTLRenderPipelineState
    private let pipelineSingle: MTLRenderPipelineState
    private let depthTestState: MTLDepthStencilState

    private var splatBuffer: MTLBuffer?
    private var sortedIndexBuffer: MTLBuffer?
    private var positionsCPU: [SIMD3<Float>] = []
    private var plyVerticalFovRad: Float?
    private var lastSortedViewZ: SIMD4<Float> = .zero
    private var hasSortedOnce: Bool = false
    private var loadTask: Task<Void, Never>?

    private(set) var loadedURL: URL?
    private(set) var isLoading: Bool = false
    private(set) var splatCount: Int = 0
    var isEnabled: Bool = true
    var onStateChanged: (() -> Void)?

    /// Smooth camera parallax offset in camera local axes (right X, up Y, forward Z) in meters.
    var parallaxOffset: SIMD3<Float> = .zero

    var hasLoadedSplats: Bool { splatBuffer != nil && splatCount > 0 }
    var isActive: Bool { isEnabled && hasLoadedSplats }

    init(
        device: MTLDevice,
        colorFormat: MTLPixelFormat = .bgra8Unorm,
        depthFormat: MTLPixelFormat = .depth32Float,
        sampleCount: Int = 4
    ) throws {
        self.device = device
        let library = try device.makeLibrary(source: Self.metalSource, options: nil)
        guard let vs = library.makeFunction(name: "gs_splat_vs"),
              let fs = library.makeFunction(name: "gs_splat_fs") else {
            throw NSError(domain: "AlicePet.3DGS", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to compile 3DGS Metal shaders"])
        }

        func makePSO(samples: Int) throws -> MTLRenderPipelineState {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vs
            desc.fragmentFunction = fs
            desc.rasterSampleCount = max(samples, 1)
            desc.depthAttachmentPixelFormat = depthFormat
            let att = desc.colorAttachments[0]!
            att.pixelFormat = colorFormat
            att.isBlendingEnabled = true
            // Premultiplied alpha blending (back-to-front) over already-rendered VRM + empty sky
            att.sourceRGBBlendFactor = .one
            att.destinationRGBBlendFactor = .oneMinusSourceAlpha
            att.sourceAlphaBlendFactor = .one
            att.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            return try device.makeRenderPipelineState(descriptor: desc)
        }

        self.pipelineMSAA = try makePSO(samples: sampleCount)
        self.pipelineSingle = try makePSO(samples: 1)

        // Compare each splat against VRM's hardware depth32Float without overwriting depth:
        //   splat behind Alice  -> fails .less -> Alice stays in front
        //   splat in front of Alice -> passes .less -> soft-edge Gaussian occludes Alice
        //   empty pixel (depth=1.0) -> all splats pass .less -> full crisp 3DGS room
        let dDesc = MTLDepthStencilDescriptor()
        dDesc.depthCompareFunction = .less
        dDesc.isDepthWriteEnabled = false
        guard let ds = device.makeDepthStencilState(descriptor: dDesc) else {
            throw NSError(domain: "AlicePet.3DGS", code: 2)
        }
        self.depthTestState = ds
    }

    func resetParallax() {
        parallaxOffset = .zero
    }

    func nudgeParallax(deltaX: Float, deltaY: Float) {
        let scale: Float = 0.0018
        parallaxOffset.x = min(max(parallaxOffset.x - deltaX * scale, -0.38), 0.38)
        parallaxOffset.y = min(max(parallaxOffset.y + deltaY * scale, -0.22), 0.22)
    }

    func unload() {
        loadTask?.cancel()
        loadTask = nil
        splatBuffer = nil
        sortedIndexBuffer = nil
        positionsCPU.removeAll(keepingCapacity: false)
        splatCount = 0
        hasSortedOnce = false
        loadedURL = nil
        isLoading = false
        parallaxOffset = .zero
    }

    private struct LoadedPayload: @unchecked Sendable {
        let splatBuffer: MTLBuffer
        let indexBuffer: MTLBuffer
        let positions: [SIMD3<Float>]
        let count: Int
        let plyVerticalFovRad: Float?
    }

    func loadAsync(from url: URL, onLoaded: (@MainActor () -> Void)? = nil) {
        unload()
        isLoading = true
        loadedURL = url
        AppLogger.shared.info("3DGS", "Loading Gaussian splats from '\(url.lastPathComponent)'...")
        let dev = self.device

        loadTask = Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let payload = try await Self.loadSplatsToMetal(url: url, device: dev)
                guard !Task.isCancelled else { return }
                await MainActor.run {
                    guard let self else { return }
                    self.splatBuffer = payload.splatBuffer
                    self.sortedIndexBuffer = payload.indexBuffer
                    self.positionsCPU = payload.positions
                    self.splatCount = payload.count
                    self.plyVerticalFovRad = payload.plyVerticalFovRad
                    self.hasSortedOnce = false
                    self.isLoading = false
                    AppLogger.shared.info("3DGS", "Ready: \(payload.count) Gaussians from '\(url.lastPathComponent)'")
                    onLoaded?()
                    self.onStateChanged?()
                }
            } catch {
                guard !Task.isCancelled else { return }
                await MainActor.run {
                    guard let self else { return }
                    self.isLoading = false
                    self.loadedURL = nil
                    AppLogger.shared.error("3DGS", "Failed to load '\(url.lastPathComponent)': \(error)")
                    self.onStateChanged?()
                }
            }
        }
    }

    func loadAndWait(from url: URL) async throws {
        unload()
        isLoading = true
        loadedURL = url
        let payload = try await Self.loadSplatsToMetal(url: url, device: device)
        splatBuffer = payload.splatBuffer
        sortedIndexBuffer = payload.indexBuffer
        positionsCPU = payload.positions
        splatCount = payload.count
        plyVerticalFovRad = payload.plyVerticalFovRad
        hasSortedOnce = false
        isLoading = false
        AppLogger.shared.info("3DGS", "Loaded (sync) \(payload.count) Gaussians from '\(url.lastPathComponent)'")
    }

    func parallaxCameraPose(baseConfig cfg: PictureWorldSceneConfig) -> (eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) {
        let baseEye = cfg.camPos
        let fwd = simd_normalize(cfg.camTarget - baseEye)
        let right = simd_normalize(simd_cross(fwd, cfg.camUp))
        let up = simd_normalize(simd_cross(right, fwd))
        let eye = baseEye + right * parallaxOffset.x + up * parallaxOffset.y + fwd * parallaxOffset.z
        let target = baseEye + fwd * 3.6
        return (eye, target, up)
    }

    /// Proper rigid + focal-alignment transform mapping OpenCV camera coordinates
    /// (`+X right, +Y down, +Z forward`, origin at base camera) into AlicePet Picture-World space.
    /// Aligns `ml-sharp`'s intrinsic focal length cleanly with `scene.json`'s `fovYDegrees` so the
    /// 3DGS floor plane matches Alice's grounded shoes without scale offset.
    func worldFromOpenCVMatrix(baseConfig cfg: PictureWorldSceneConfig) -> matrix_float4x4 {
        let baseEye = cfg.camPos
        let fwd = simd_normalize(cfg.camTarget - baseEye)
        let right = simd_normalize(simd_cross(fwd, cfg.camUp))
        let up = simd_normalize(simd_cross(right, fwd))
        var scale: Float = 1.0
        if let plyFovY = plyVerticalFovRad, plyFovY > 0.1 {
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

    /// Draws the 3DGS room OVER the already-rendered VRM color + depth buffers (using `.less`
    /// depth test with depth writes off) so foreground splats smoothly occlude Alice while
    /// background splats stay behind Alice.
    func encodeOverlayPass(
        commandBuffer: MTLCommandBuffer,
        colorTexture: MTLTexture,
        resolveTexture: MTLTexture?,
        depthTexture: MTLTexture,
        projectionMatrix: matrix_float4x4,
        worldViewMatrix: matrix_float4x4,
        baseConfig: PictureWorldSceneConfig
    ) {
        guard isActive, let splatBuffer, let sortedIndexBuffer, splatCount > 0 else { return }

        let splatView = worldViewMatrix * worldFromOpenCVMatrix(baseConfig: baseConfig)
        // Row 2 of splatView gives right-handed camera-space Z (more negative = farther).
        let viewZRow = SIMD4<Float>(splatView.columns.0.z, splatView.columns.1.z, splatView.columns.2.z, splatView.columns.3.z)
        if !hasSortedOnce || simd_length(viewZRow - lastSortedViewZ) > 0.004 {
            radixSortBackToFront(viewZRow: viewZRow, into: sortedIndexBuffer)
            lastSortedViewZ = viewZRow
            hasSortedOnce = true
        }

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = colorTexture
        rpd.colorAttachments[0].loadAction = .load
        if let resolveTexture {
            rpd.colorAttachments[0].resolveTexture = resolveTexture
            rpd.colorAttachments[0].storeAction = .multisampleResolve
        } else {
            rpd.colorAttachments[0].storeAction = .store
        }
        rpd.depthAttachment.texture = depthTexture
        rpd.depthAttachment.loadAction = .load
        rpd.depthAttachment.storeAction = .dontCare

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else { return }
        let w = Float(colorTexture.width)
        let h = Float(colorTexture.height)
        var uniforms = Uniforms(
            view: splatView,
            projection: projectionMatrix,
            screenSize: SIMD2<Float>(w, h),
            focal: SIMD2<Float>(w * projectionMatrix.columns.0.x * 0.5, h * projectionMatrix.columns.1.y * 0.5)
        )

        encoder.setRenderPipelineState(colorTexture.sampleCount > 1 ? pipelineMSAA : pipelineSingle)
        encoder.setDepthStencilState(depthTestState)
        encoder.setVertexBuffer(splatBuffer, offset: 0, index: 0)
        encoder.setVertexBuffer(sortedIndexBuffer, offset: 0, index: 1)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 2)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: splatCount)
        encoder.endEncoding()
    }

    // MARK: - Fast 2-Pass 16-Bit Radix Sort (~12ms for 1.18M splats on M1)

    private func radixSortBackToFront(viewZRow: SIMD4<Float>, into outBuffer: MTLBuffer) {
        let n = positionsCPU.count
        guard n > 0 else { return }

        // Map camera-space forward distance d = -zCam into 16-bit keys (back-to-front => largest d first => key = 65535 - q)
        var keys = [UInt16](repeating: 0, count: n)
        var tmpIdx = [UInt32](repeating: 0, count: n)
        var tmpKeys = [UInt16](repeating: 0, count: n)
        var countsLo = [Int](repeating: 0, count: 256)
        var countsHi = [Int](repeating: 0, count: 256)

        let vx = viewZRow.x, vy = viewZRow.y, vz = viewZRow.z, vw = viewZRow.w
        // Log-like reciprocal depth mapping gives high precision both up close (0.2m..5m) and far (5m..100m).
        positionsCPU.withUnsafeBufferPointer { posPtr in
            keys.withUnsafeMutableBufferPointer { keyPtr in
                for i in 0..<n {
                    let p = posPtr[i]
                    let dist = -(vx * p.x + vy * p.y + vz * p.z + vw)
                    let k: UInt16
                    if dist <= 0.05 {
                        k = 65535
                    } else {
                        // Nearer -> larger `1/(dist+0.5)` -> larger key (drawn later, on top)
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

        // Pass 1 (low byte)
        for i in 0..<n {
            let k = keys[i]
            let bucket = Int(k & 0xFF)
            let dst = offLo[bucket]
            offLo[bucket] = dst + 1
            tmpIdx[dst] = UInt32(i)
            tmpKeys[dst] = k
        }

        // Pass 2 (high byte) directly into Metal shared buffer
        let dstPtr = outBuffer.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0..<n {
            let k = tmpKeys[i]
            let bucket = Int(k >> 8)
            let dst = offHi[bucket]
            offHi[bucket] = dst + 1
            dstPtr[dst] = tmpIdx[i]
        }
    }

    // MARK: - SplatIO Loader

    nonisolated private static func loadSplatsToMetal(
        url: URL,
        device: MTLDevice
    ) async throws -> LoadedPayload {
        let (isLinearRGB, plyFovY) = inspectSharpPLYMetadata(url: url)
        let reader = try AutodetectSceneReader(url)
        var points: [SplatPoint] = []
        points.reserveCapacity(1_200_000)
        for try await batch in try await reader.read() {
            points.append(contentsOf: batch)
        }
        guard !points.isEmpty else {
            throw NSError(domain: "AlicePet.3DGS", code: 3, userInfo: [NSLocalizedDescriptionKey: "No Gaussians in \(url.lastPathComponent)"])
        }

        var gpuSplats = [GPUSplat]()
        var positions = [SIMD3<Float>]()
        gpuSplats.reserveCapacity(points.count)
        positions.reserveCapacity(points.count)

        for pt in points {
            let pos = pt.position
            let rawRGB = pt.color.asSRGBFloat
            let rgb: SIMD3<Float> = isLinearRGB
                ? SIMD3<Float>(linearToSRGB(rawRGB.x), linearToSRGB(rawRGB.y), linearToSRGB(rawRGB.z))
                : rawRGB
            let op = pt.opacity.asLinearFloat
            let sc = pt.scale.asLinearFloat
            let R = simd_float3x3(pt.rotation.normalized)
            let RS = simd_float3x3(columns: (R.columns.0 * sc.x, R.columns.1 * sc.y, R.columns.2 * sc.z))
            let C = RS * RS.transpose

            gpuSplats.append(GPUSplat(
                posOpacity: SIMD4<Float>(pos.x, pos.y, pos.z, op),
                colorPad: SIMD4<Float>(min(max(rgb.x, 0), 1), min(max(rgb.y, 0), 1), min(max(rgb.z, 0), 1), 0),
                covA: SIMD4<Float>(C[0][0], C[0][1], C[0][2], C[1][1]),
                covB: SIMD4<Float>(C[1][2], C[2][2], 0, 0)
            ))
            positions.append(pos)
        }

        let count = gpuSplats.count
        guard let splatBuf = device.makeBuffer(bytes: gpuSplats, length: count * MemoryLayout<GPUSplat>.stride, options: .storageModeShared),
              let idxBuf = device.makeBuffer(length: count * MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
            throw NSError(domain: "AlicePet.3DGS", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate Metal 3DGS buffers"])
        }
        return LoadedPayload(
            splatBuffer: splatBuf,
            indexBuffer: idxBuf,
            positions: positions,
            count: count,
            plyVerticalFovRad: plyFovY
        )
    }

    nonisolated private static func inspectSharpPLYMetadata(url: URL) -> (isLinearRGB: Bool, verticalFovRad: Float?) {
        guard url.pathExtension.lowercased() == "ply",
              let data = try? Data(contentsOf: url, options: .mappedIfSafe),
              let endRange = data.range(of: Data("end_header\n".utf8)),
              let header = String(data: data[..<endRange.lowerBound], encoding: .ascii) else {
            return (false, nil)
        }
        let isSharp = header.contains("element color_space") && header.contains("element intrinsic")
        guard isSharp else { return (false, nil) }

        // Parse ml-sharp's trailing metadata elements after vertex + extrinsic(16f) -> intrinsic(9f) + image_size(2u)
        var vertexCount = 0
        for line in header.split(separator: "\n") where line.hasPrefix("element vertex ") {
            vertexCount = Int(line.split(separator: " ").last ?? "0") ?? 0
        }
        let intrinsicOffset = endRange.upperBound + vertexCount * 14 * 4 + 16 * 4
        let imageSizeOffset = intrinsicOffset + 9 * 4
        guard imageSizeOffset + 8 <= data.count else { return (true, nil) }

        let fy: Float = data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: intrinsicOffset + 4 * 4, as: Float.self)
        }
        let imgH: UInt32 = data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: imageSizeOffset + 4, as: UInt32.self)
        }
        guard fy > 10.0, imgH > 10 else { return (true, nil) }
        let fovYRad = 2.0 * atan((Float(imgH) * 0.5) / fy)
        return (true, fovYRad)
    }

    nonisolated private static func linearToSRGB(_ v: Float) -> Float {
        let c = min(max(v, 0), 1)
        return c <= 0.0031308 ? (12.92 * c) : (1.055 * pow(c, 1.0 / 2.4) - 0.055)
    }

    // MARK: - Runtime Metal EWA Gaussian Splatting Shaders

    private static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct GPUSplat {
        float4 posOpacity;
        float4 colorPad;
        float4 covA;
        float4 covB;
    };

    struct GSUniforms {
        float4x4 view;
        float4x4 projection;
        float2 screenSize;
        float2 focal;
    };

    struct GSVSOut {
        float4 position [[position]];
        float2 offsetPx;
        float3 conic;
        half4 colorAlpha;
    };

    vertex GSVSOut gs_splat_vs(
        uint vid [[vertex_id]],
        uint iid [[instance_id]],
        constant GPUSplat* splats [[buffer(0)]],
        constant uint* sortedIdx [[buffer(1)]],
        constant GSUniforms& u [[buffer(2)]]
    ) {
        GSVSOut out;
        uint idx = sortedIdx[iid];
        GPUSplat s = splats[idx];
        float4 pCam = u.view * float4(s.posOpacity.xyz, 1.0);
        // Right-handed camera space: visible points have pCam.z < -0.15
        if (pCam.z >= -0.15) {
            out.position = float4(2.0, 2.0, 2.0, 1.0);
            out.colorAlpha = half4(0);
            out.offsetPx = float2(0);
            out.conic = float3(1, 0, 1);
            return out;
        }

        float4 clip = u.projection * pCam;
        if (clip.w <= 1e-4) {
            out.position = float4(2.0, 2.0, 2.0, 1.0);
            out.colorAlpha = half4(0);
            out.offsetPx = float2(0);
            out.conic = float3(1, 0, 1);
            return out;
        }
        float3 ndc = clip.xyz / clip.w;
        // Clamp distant outdoor splats (e.g. >50m trees/sky seen through glass windows) to 0.9999
        // instead of clipping them away to black.
        if (ndc.z < 0.0 || abs(ndc.x) > 1.4 || abs(ndc.y) > 1.4) {
            out.position = float4(2.0, 2.0, 2.0, 1.0);
            out.colorAlpha = half4(0);
            out.offsetPx = float2(0);
            out.conic = float3(1, 0, 1);
            return out;
        }
        float clampedDepth = min(ndc.z, 0.9999);

        float3x3 W = float3x3(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
        float3x3 Sigma3D = float3x3(
            float3(s.covA.x, s.covA.y, s.covA.z),
            float3(s.covA.y, s.covA.w, s.covB.x),
            float3(s.covA.z, s.covB.x, s.covB.y)
        );
        float3x3 SigmaCam = W * Sigma3D * transpose(W);

        // Right-handed perspective Jacobian: x_px = fx * (x / -z), y_px = -fy * (y / -z)
        float dist = -pCam.z;
        float invD = 1.0 / dist;
        float invD2 = invD * invD;
        float tx = clamp(pCam.x * invD, -1.5, 1.5) * dist;
        float ty = clamp(pCam.y * invD, -1.5, 1.5) * dist;

        float3 j0 = float3(u.focal.x * invD, 0.0, u.focal.x * tx * invD2);
        float3 j1 = float3(0.0, -u.focal.y * invD, -u.focal.y * ty * invD2);
        float3 t0 = SigmaCam * j0;
        float3 t1 = SigmaCam * j1;

        float a = dot(j0, t0) + 0.3;
        float b = dot(j0, t1);
        float c = dot(j1, t1) + 0.3;
        float det = a * c - b * b;
        if (det <= 1e-6) {
            out.position = float4(2.0, 2.0, 2.0, 1.0);
            out.colorAlpha = half4(0);
            out.offsetPx = float2(0);
            out.conic = float3(1, 0, 1);
            return out;
        }

        float invDet = 1.0 / det;
        float3 conic = float3(c * invDet, -b * invDet, a * invDet);
        float mid = 0.5 * (a + c);
        float disc = sqrt(max(0.1, mid * mid - det));
        float radius = min(ceil(3.0 * sqrt(mid + disc)), 160.0);

        float2 corners[4] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1) };
        float2 offsetPx = corners[vid] * radius;
        float2 ndcOffset = float2(offsetPx.x * 2.0 / u.screenSize.x, -offsetPx.y * 2.0 / u.screenSize.y);

        out.position = float4(ndc.xy + ndcOffset, clampedDepth, 1.0);
        out.offsetPx = offsetPx;
        out.conic = conic;
        out.colorAlpha = half4(half3(s.colorPad.rgb), half(s.posOpacity.w));
        return out;
    }

    fragment half4 gs_splat_fs(GSVSOut in [[stage_in]]) {
        float2 d = in.offsetPx;
        float power = -0.5 * (in.conic.x * d.x * d.x + 2.0 * in.conic.y * d.x * d.y + in.conic.z * d.y * d.y);
        if (power > 0.0 || power < -9.0) discard_fragment();
        half alpha = min(half(0.99), in.colorAlpha.a * half(exp(power)));
        if (alpha < half(1.0 / 255.0)) discard_fragment();
        return half4(in.colorAlpha.rgb * alpha, alpha);
    }
    """
}

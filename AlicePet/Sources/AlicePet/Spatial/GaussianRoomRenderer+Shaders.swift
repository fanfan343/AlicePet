import Foundation
import Metal
import SplatIO
import simd

extension GaussianRoomRenderer {
    struct GPUSplat {
        var posOpacity: SIMD4<Float> // xyz (OpenCV cam space), opacity
        var colorPad: SIMD4<Float>   // sRGB rgb, 0
        var covA: SIMD4<Float>       // c00, c01, c02, c11
        var covB: SIMD4<Float>       // c12, c22, 0, 0
    }

    struct Uniforms {
        var view: matrix_float4x4
        var projection: matrix_float4x4
        var screenSize: SIMD2<Float>
        var focal: SIMD2<Float>
        var clipParams: SIMD2<Float> // x = nearZ, y = farZ
    }

    struct LoadedPayload: @unchecked Sendable {
        let splatBuffer: MTLBuffer
        let indexBufferA: MTLBuffer
        let indexBufferB: MTLBuffer
        let positions: [SIMD3<Float>]
        let count: Int
        let plyVerticalFovRad: Float?
        let plyImageSize: (width: Int, height: Int)?
        let alignedGeometry: SceneGeometryBuilder.BuiltGeometry?
        let alignedFovYDegrees: Float?
        let alignedDepthMeters: [Float]
        let alignedDepthSize: (width: Int, height: Int)
    }

    // MARK: - SplatIO Loader + Single-Source-of-Truth Floor & Grid Alignment

    nonisolated static func loadSplatsToMetal(
        url: URL,
        device: MTLDevice,
        fallbackAspect: Float,
        fallbackFovYDegrees: Float
    ) async throws -> LoadedPayload {
        let meta = inspectSharpPLYMetadata(url: url)
        let reader = try AutodetectSceneReader(url)
        var points: [SplatPoint] = []
        points.reserveCapacity(1_200_000)
        for try await batch in try await reader.read() {
            points.append(contentsOf: batch)
        }
        guard !points.isEmpty else {
            throw NSError(
                domain: "AlicePet.3DGS",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "No Gaussians in \(url.lastPathComponent)"]
            )
        }

        var gpuSplats = [GPUSplat]()
        var positions = [SIMD3<Float>]()
        var opacities = [Float]()
        var maxScales = [Float]()
        gpuSplats.reserveCapacity(points.count)
        positions.reserveCapacity(points.count)
        opacities.reserveCapacity(points.count)
        maxScales.reserveCapacity(points.count)

        for pt in points {
            let pos = pt.position
            let rawRGB = pt.color.asSRGBFloat
            let rgb: SIMD3<Float> = meta.isLinearRGB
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
            opacities.append(op)
            maxScales.append(max(sc.x, max(sc.y, sc.z)))
        }

        let count = gpuSplats.count
        let idxByteLen = count * MemoryLayout<UInt32>.stride
        guard let splatBuf = device.makeBuffer(
            bytes: gpuSplats,
            length: count * MemoryLayout<GPUSplat>.stride,
            options: .storageModeShared
        ),
              let idxBufA = device.makeBuffer(length: idxByteLen, options: .storageModeShared),
              let idxBufB = device.makeBuffer(length: idxByteLen, options: .storageModeShared) else {
            throw NSError(
                domain: "AlicePet.3DGS",
                code: 4,
                userInfo: [NSLocalizedDescriptionKey: "Failed to allocate Metal 3DGS buffers"]
            )
        }

        // Fit floor plane, world camera, quadratic groundSurface, and 2D walkableGrid
        // directly from the PLY/SPZ Gaussian point cloud (Single Source of Truth).
        let fovYDeg: Float = meta.verticalFovRad.map { $0 * 180.0 / .pi } ?? fallbackFovYDegrees
        let imgW = meta.imageSize?.width ?? Int(round(720.0 * max(fallbackAspect, 0.25)))
        let imgH = meta.imageSize?.height ?? 720
        let (depthGrid, gridW, gridH) = projectOpaqueSplatsToDepthGrid(
            positions: positions,
            opacities: opacities,
            maxScales: maxScales,
            fovYDegrees: fovYDeg,
            imageWidth: imgW,
            imageHeight: imgH
        )
        let builtGeom = SceneGeometryBuilder.build(
            depthMeters: depthGrid,
            depthWidth: gridW,
            depthHeight: gridH,
            imageWidth: imgW,
            imageHeight: imgH,
            fovYDegrees: fovYDeg
        )

        return LoadedPayload(
            splatBuffer: splatBuf,
            indexBufferA: idxBufA,
            indexBufferB: idxBufB,
            positions: positions,
            count: count,
            plyVerticalFovRad: meta.verticalFovRad,
            plyImageSize: meta.imageSize,
            alignedGeometry: builtGeom,
            alignedFovYDegrees: fovYDeg,
            alignedDepthMeters: depthGrid,
            alignedDepthSize: (gridW, gridH)
        )
    }

    /// Projects opaque 3DGS splat centers (OpenCV camera space: +X right, +Y down, +Z forward)
    /// into a clean 2D metric depth grid so `SceneGeometryBuilder` fits the exact floor plane
    /// and walkable grid directly from the `.ply`/`.spz` geometry itself.
    nonisolated static func projectOpaqueSplatsToDepthGrid(
        positions: [SIMD3<Float>],
        opacities: [Float],
        maxScales: [Float],
        fovYDegrees: Float,
        imageWidth: Int,
        imageHeight: Int
    ) -> ([Float], Int, Int) {
        let aspect = Float(imageWidth) / max(Float(imageHeight), 1.0)
        let gridW = 240
        let gridH = max(96, Int((Float(gridW) / max(aspect, 0.25)).rounded()))
        let tanHalfY = tan(fovYDegrees * .pi / 360.0)
        let tanHalfX = tanHalfY * aspect
        let fyGrid = (Float(gridH) * 0.5) / max(tanHalfY, 1e-4)

        var zBuf = [Float](repeating: Float.greatestFiniteMagnitude, count: gridW * gridH)
        let n = positions.count
        for i in 0..<n {
            if opacities[i] < 0.45 { continue }
            let p = positions[i]
            let z = p.z
            if !z.isFinite || z <= 0.35 || z >= 49.0 { continue }

            let u = (p.x / z) / tanHalfX
            let vDown = (p.y / z) / tanHalfY
            if abs(u) > 1.0 || abs(vDown) > 1.0 { continue }

            let cx = min(gridW - 1, max(0, Int((u * 0.5 + 0.5) * Float(gridW))))
            let cy = min(gridH - 1, max(0, Int((vDown * 0.5 + 0.5) * Float(gridH))))
            let rPx = min(2, max(0, Int(ceil(maxScales[i] * fyGrid / z))))

            let y0 = max(0, cy - rPx)
            let y1 = min(gridH - 1, cy + rPx)
            let x0 = max(0, cx - rPx)
            let x1 = min(gridW - 1, cx + rPx)
            for yy in y0...y1 {
                let row = yy * gridW
                for xx in x0...x1 {
                    if z < zBuf[row + xx] {
                        zBuf[row + xx] = z
                    }
                }
            }
        }

        // Convert sentinel values to 0, fill isolated 1px holes, then 3x3 median filter to suppress floaters.
        var filled = [Float](repeating: 0, count: gridW * gridH)
        for i in 0..<(gridW * gridH) {
            filled[i] = zBuf[i] < 49.0 ? zBuf[i] : 0
        }
        var pass1 = filled
        var scratch = [Float]()
        scratch.reserveCapacity(9)
        for y in 1..<(gridH - 1) {
            for x in 1..<(gridW - 1) {
                let idx = y * gridW + x
                if filled[idx] > 0 { continue }
                scratch.removeAll(keepingCapacity: true)
                for dy in -1...1 {
                    let row = (y + dy) * gridW
                    for dx in -1...1 {
                        let v = filled[row + x + dx]
                        if v > 0 { scratch.append(v) }
                    }
                }
                if !scratch.isEmpty {
                    scratch.sort()
                    pass1[idx] = scratch[scratch.count / 2]
                }
            }
        }

        var filtered = pass1
        for y in 1..<(gridH - 1) {
            for x in 1..<(gridW - 1) {
                let idx = y * gridW + x
                if pass1[idx] <= 0 { continue }
                scratch.removeAll(keepingCapacity: true)
                for dy in -1...1 {
                    let row = (y + dy) * gridW
                    for dx in -1...1 {
                        let v = pass1[row + x + dx]
                        if v > 0 { scratch.append(v) }
                    }
                }
                if scratch.count >= 3 {
                    scratch.sort()
                    filtered[idx] = scratch[scratch.count / 2]
                }
            }
        }
        return (filtered, gridW, gridH)
    }

    nonisolated static func inspectSharpPLYMetadata(
        url: URL
    ) -> (isLinearRGB: Bool, verticalFovRad: Float?, imageSize: (width: Int, height: Int)?) {
        guard url.pathExtension.lowercased() == "ply",
              let data = try? Data(contentsOf: url, options: .mappedIfSafe),
              let endRange = data.range(of: Data("end_header\n".utf8)),
              let header = String(data: data[..<endRange.lowerBound], encoding: .ascii) else {
            return (false, nil, nil)
        }
        let isSharp = header.contains("element color_space") && header.contains("element intrinsic")
        guard isSharp else { return (false, nil, nil) }

        var vertexCount = 0
        for line in header.split(separator: "\n") where line.hasPrefix("element vertex ") {
            vertexCount = Int(line.split(separator: " ").last ?? "0") ?? 0
        }
        let intrinsicOffset = endRange.upperBound + vertexCount * 14 * 4 + 16 * 4
        let imageSizeOffset = intrinsicOffset + 9 * 4
        guard imageSizeOffset + 8 <= data.count else { return (true, nil, nil) }

        let fy: Float = data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: intrinsicOffset + 4 * 4, as: Float.self)
        }
        let imgW: UInt32 = data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: imageSizeOffset, as: UInt32.self)
        }
        let imgH: UInt32 = data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: imageSizeOffset + 4, as: UInt32.self)
        }
        guard fy > 10.0, imgW > 10, imgH > 10 else { return (true, nil, nil) }
        let fovYRad = 2.0 * atan((Float(imgH) * 0.5) / fy)
        return (true, fovYRad, (Int(imgW), Int(imgH)))
    }

    nonisolated private static func linearToSRGB(_ v: Float) -> Float {
        let c = min(max(v, 0), 1)
        return c <= 0.0031308 ? (12.92 * c) : (1.055 * pow(c, 1.0 / 2.4) - 0.055)
    }

    // MARK: - Runtime Metal EWA Gaussian Splatting MRT Shaders (1x Non-MSAA Color + Linear Depth)

    static let metalSource = """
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
        float2 clipParams; // x = nearZ, y = farZ
    };

    struct GSVSOut {
        float4 position [[position]];
        float2 offsetPx;
        float3 conic;
        half4 colorAlpha;
        float linearDist;
    };

    struct GSMRTOut {
        half4 color [[color(0)]];
        half4 depthAccum [[color(1)]]; // r = linearDist * alpha, g = alpha, b = 0, a = alpha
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
            out.linearDist = u.clipParams.y;
            return out;
        }

        float4 clip = u.projection * pCam;
        if (clip.w <= 1e-4) {
            out.position = float4(2.0, 2.0, 2.0, 1.0);
            out.colorAlpha = half4(0);
            out.offsetPx = float2(0);
            out.conic = float3(1, 0, 1);
            out.linearDist = u.clipParams.y;
            return out;
        }
        float3 ndc = clip.xyz / clip.w;
        if (ndc.z < 0.0 || abs(ndc.x) > 1.4 || abs(ndc.y) > 1.4) {
            out.position = float4(2.0, 2.0, 2.0, 1.0);
            out.colorAlpha = half4(0);
            out.offsetPx = float2(0);
            out.conic = float3(1, 0, 1);
            out.linearDist = u.clipParams.y;
            return out;
        }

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
            out.linearDist = u.clipParams.y;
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

        out.position = float4(ndc.xy + ndcOffset, 0.0, 1.0);
        out.offsetPx = offsetPx;
        out.conic = conic;
        out.colorAlpha = half4(half3(s.colorPad.rgb), half(s.posOpacity.w));
        out.linearDist = clamp(dist, u.clipParams.x + 0.01, u.clipParams.y - 0.1);
        return out;
    }

    fragment GSMRTOut gs_splat_mrt_fs(GSVSOut in [[stage_in]]) {
        float2 d = in.offsetPx;
        float power = -0.5 * (in.conic.x * d.x * d.x + 2.0 * in.conic.y * d.x * d.y + in.conic.z * d.y * d.y);
        if (power > 0.0 || power < -9.0) discard_fragment();
        half alpha = min(half(0.99), in.colorAlpha.a * half(exp(power)));
        if (alpha < half(1.0 / 255.0)) discard_fragment();
        GSMRTOut out;
        out.color = half4(in.colorAlpha.rgb * alpha, alpha);
        out.depthAccum = half4(half(in.linearDist) * alpha, alpha, half(0.0), alpha);
        return out;
    }
    """
}

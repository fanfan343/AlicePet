import AppKit
import CoreGraphics
import CoreML
import Foundation
import simd

/// Pure-Swift native Apple Core ML room builder using Apple's `DepthPro2-coreml` (`.mlpackage`).
/// Runs completely in-process with ZERO Python dependencies, caches compiled `.mlmodelc` bundles,
/// locks `computeUnits = .cpuAndGPU` (avoiding slow M1 ANE graph compilation), and releases model
/// memory immediately after writing `bg.png`, `depth.bin`, and `scene.json`.
enum CoreMLDepthSceneBuilder {
    struct ModelLocations: Sendable {
        let depthPackageURL: URL
        let fovPackageURL: URL
        let depthModelName: String
    }

    struct BuildReport: Sendable {
        let outDir: URL
        let modelName: String
        let imageWidth: Int
        let imageHeight: Int
        let depthWidth: Int
        let depthHeight: Int
        let fovYDegrees: Float
        let camHeightMeters: Float
        let walkableAreaM2: Float
        let inferMs: Double
        let totalMs: Double
    }

    static let searchDirectories: [URL] = [
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/AlicePet/coreml_models", isDirectory: true),
        Bundle.main.bundleURL.deletingLastPathComponent()
            .appendingPathComponent("services/scene/coreml_models", isDirectory: true),
        URL(fileURLWithPath: "/Users/funnyliu/Downloads/VRM项目/services/scene/coreml_models", isDirectory: true),
        URL(fileURLWithPath: "/Users/funnyliu/Downloads/VRM项目/scenes/_test/_compare_dp2/coreml_models", isDirectory: true),
    ]

    static func locateModels() -> ModelLocations? {
        let fm = FileManager.default
        let depthCandidates = ["depthpro2-b_w4.mlpackage", "depthpro2-s_w4.mlpackage"]
        let fovName = "depthpro2-fov_512x896.mlpackage"

        var foundDepth: (URL, String)?
        var foundFov: URL?

        for dir in searchDirectories {
            if foundFov == nil {
                let fovURL = dir.appendingPathComponent(fovName, isDirectory: true)
                if fm.fileExists(atPath: fovURL.path) {
                    foundFov = fovURL
                }
            }
            if foundDepth == nil {
                for name in depthCandidates {
                    let url = dir.appendingPathComponent(name, isDirectory: true)
                    if fm.fileExists(atPath: url.path) {
                        foundDepth = (url, name.replacingOccurrences(of: ".mlpackage", with: ""))
                        break
                    }
                }
            }
            if let d = foundDepth, let f = foundFov {
                return ModelLocations(depthPackageURL: d.0, fovPackageURL: f, depthModelName: d.1)
            }
        }
        return nil
    }

    /// Builds a complete Picture-World room directory (`bg.png`, `depth.bin`, `scene.json`) from
    /// any 2D photo/illustration using native Swift Core ML (`DepthPro2-coreml`).
    static func buildScene(
        from imageURL: URL,
        outDir: URL,
        displayName: String? = nil,
        functionName: String = "res_1280x720"
    ) throws -> BuildReport {
        let tTotal0 = CFAbsoluteTimeGetCurrent()
        guard let models = locateModels() else {
            throw NSError(
                domain: "AlicePet.CoreMLScene",
                code: 1,
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "未找到 DepthPro2 Core ML 模型包（需要 depthpro2-s_w4.mlpackage 或 depthpro2-b_w4.mlpackage 与 depthpro2-fov_512x896.mlpackage，可放置于 ~/Library/Application Support/AlicePet/coreml_models/）。",
                ]
            )
        }

        let fm = FileManager.default
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)

        guard let nsImage = NSImage(contentsOf: imageURL),
              let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            throw NSError(domain: "AlicePet.CoreMLScene", code: 2, userInfo: [NSLocalizedDescriptionKey: "无法读取图片：\(imageURL.lastPathComponent)"])
        }
        let imgW = cgImage.width
        let imgH = cgImage.height

        // Write bg.png at native original resolution for crisp backdrop rendering.
        let bgOutURL = outDir.appendingPathComponent("bg.png")
        try savePNG(cgImage: cgImage, to: bgOutURL)

        let (depW, depH) = parseFunctionSize(functionName) ?? (1280, 720)

        let tInf0 = CFAbsoluteTimeGetCurrent()
        // 1. Estimate horizontal FOV via depthpro2-fov_512x896.mlpackage
        let fovHDeg = try estimateHorizontalFOV(cgImage: cgImage, fovPackageURL: models.fovPackageURL)
        let imgAspect = Float(imgW) / max(Float(imgH), 1.0)
        let tanHalfX = tan((fovHDeg * .pi / 180.0) * 0.5)
        let tanHalfY = tanHalfX / imgAspect
        let fovYDeg = min(max(atan(tanHalfY) * 2.0 * 180.0 / .pi, 20.0), 90.0)

        // 2. Estimate focal-normalized inverse depth via depthpro2-{s,b}_w4.mlpackage on .cpuAndGPU
        let invDepth = try estimateInverseDepth(
            cgImage: cgImage,
            depthPackageURL: models.depthPackageURL,
            functionName: functionName,
            width: depW,
            height: depH
        )
        let inferMs = (CFAbsoluteTimeGetCurrent() - tInf0) * 1000.0

        // Convert inverse_depth -> metric forward-Z depth in meters: depth = f_px / (W * inv_depth)
        let fPxDep = (Float(depW) * 0.5) / max(tanHalfX, 1e-4)
        var depthMeters = [Float](repeating: 48.0, count: depW * depH)
        let scaleFactor = fPxDep / Float(depW)
        for i in 0..<(depW * depH) {
            let inv = invDepth[i]
            if inv.isFinite && inv > 1e-5 {
                depthMeters[i] = min(max(scaleFactor / inv, 0.1), 48.0)
            }
        }

        // Write depth.bin (float32, positive forward-Z meters)
        let depthBinURL = outDir.appendingPathComponent("depth.bin")
        try depthMeters.withUnsafeBytes { try Data($0).write(to: depthBinURL, options: .atomic) }

        // 3. Reconstruct camera extrinsics, quadratic ground surface, and 2D A* walkable grid in Swift.
        let geom = SceneGeometryBuilder.build(
            depthMeters: depthMeters,
            depthWidth: depW,
            depthHeight: depH,
            imageWidth: imgW,
            imageHeight: imgH,
            fovYDegrees: fovYDeg
        )

        // Preserve any existing VLM/manual anchors if rebuilding an existing room folder.
        let sceneJSONURL = outDir.appendingPathComponent("scene.json")
        var existingAnchors: [SceneAnchor]?
        if let prevData = try? Data(contentsOf: sceneJSONURL),
           let prevCfg = try? JSONDecoder().decode(PictureWorldSceneConfig.self, from: prevData) {
            existingAnchors = prevCfg.anchors
        }

        let cfg = PictureWorldSceneConfig(
            version: 1,
            name: displayName ?? imageURL.deletingPathExtension().lastPathComponent,
            imageWidth: imgW,
            imageHeight: imgH,
            depthWidth: depW,
            depthHeight: depH,
            fovYDegrees: fovYDeg,
            cameraPosition: [geom.camPos.x, geom.camPos.y, geom.camPos.z],
            cameraTarget: [geom.camTarget.x, geom.camTarget.y, geom.camTarget.z],
            cameraUp: [geom.camUp.x, geom.camUp.y, geom.camUp.z],
            avatarSpawnPosition: [geom.spawnWorld.x, 0.0, geom.spawnWorld.z],
            avatarSpawnYawRad: 0.0,
            avatarScale: 1.0,
            walkBoundsMin: geom.walkBoundsMin,
            walkBoundsMax: geom.walkBoundsMax,
            nearClip: 0.05,
            farClip: 50.0,
            lightingPreset: "warm_lamp",
            anchors: existingAnchors,
            walkableGrid: geom.walkableGrid
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let jsonData = try encoder.encode(cfg)
        try jsonData.write(to: sceneJSONURL, options: .atomic)

        let totalMs = (CFAbsoluteTimeGetCurrent() - tTotal0) * 1000.0
        let areaM2 = Float(geom.walkableCells) * SceneGeometryBuilder.cellMeters * SceneGeometryBuilder.cellMeters
        return BuildReport(
            outDir: outDir,
            modelName: models.depthModelName,
            imageWidth: imgW,
            imageHeight: imgH,
            depthWidth: depW,
            depthHeight: depH,
            fovYDegrees: fovYDeg,
            camHeightMeters: geom.camPos.y,
            walkableAreaM2: areaM2,
            inferMs: inferMs,
            totalMs: totalMs
        )
    }

    // MARK: - Core ML Execution Helpers

    private static func cachedCompiledModelURL(for packageURL: URL) throws -> URL {
        let fm = FileManager.default
        let cacheRoot = fm.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Caches/AlicePet/CoreML", isDirectory: true)
        try fm.createDirectory(at: cacheRoot, withIntermediateDirectories: true)

        let stem = packageURL.deletingPathExtension().lastPathComponent
        let dest = cacheRoot.appendingPathComponent("\(stem).mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: dest.path) {
            return dest
        }
        let tempCompiled = try MLModel.compileModel(at: packageURL)
        do {
            try fm.moveItem(at: tempCompiled, to: dest)
            return dest
        } catch {
            return tempCompiled
        }
    }

    private static func estimateHorizontalFOV(cgImage: CGImage, fovPackageURL: URL) throws -> Float {
        let compiled = try cachedCompiledModelURL(for: fovPackageURL)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndGPU
        let model = try MLModel(contentsOf: compiled, configuration: cfg)
        let inName = model.modelDescription.inputDescriptionsByName.keys.first ?? "frame"
        let dtype = model.modelDescription.inputDescriptionsByName[inName]?.multiArrayConstraint?.dataType ?? .float16
        let rgba = try rasterizeRGBA(cgImage: cgImage, width: 896, height: 512)
        let arr = try makeNormalizedArray(rgba: rgba, width: 896, height: 512, dataType: dtype)
        let input = try MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(multiArray: arr)])
        let output = try model.prediction(from: input)
        for name in output.featureNames {
            if let ma = output.featureValue(for: name)?.multiArrayValue, ma.count > 0 {
                let deg = Float(ma[0].doubleValue)
                if deg.isFinite && deg > 15.0 && deg < 140.0 {
                    return deg
                }
            }
        }
        return 68.0
    }

    private static func estimateInverseDepth(
        cgImage: CGImage,
        depthPackageURL: URL,
        functionName: String,
        width: Int,
        height: Int
    ) throws -> [Float] {
        let compiled = try cachedCompiledModelURL(for: depthPackageURL)
        let cfg = MLModelConfiguration()
        // CRITICAL on Apple Silicon M1: .cpuAndGPU avoids 90s ANE plan compilation hangs and runs ~2.7x faster.
        cfg.computeUnits = .cpuAndGPU
        cfg.functionName = functionName
        let model = try MLModel(contentsOf: compiled, configuration: cfg)
        let state = model.makeState()

        let rgba = try rasterizeRGBA(cgImage: cgImage, width: width, height: height)
        let arr = try makeNormalizedArray(rgba: rgba, width: width, height: height, dataType: .float16)
        let input = try MLDictionaryFeatureProvider(dictionary: ["frame": MLFeatureValue(multiArray: arr)])
        let output = try model.prediction(from: input, using: state)
        guard let ma = output.featureValue(for: "inverse_depth")?.multiArrayValue else {
            throw NSError(domain: "AlicePet.CoreMLScene", code: 3, userInfo: [NSLocalizedDescriptionKey: "Core ML 模型未输出 inverse_depth"])
        }

        let count = width * height
        var out = [Float](repeating: 0, count: count)
        if ma.dataType == .float16 {
            let ptr = ma.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<count { out[i] = Float(ptr[i]) }
        } else {
            let ptr = ma.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<count { out[i] = ptr[i] }
        }
        return out
    }

    private static func rasterizeRGBA(cgImage: CGImage, width: Int, height: Int) throws -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: width * height * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        let info = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue
        guard let ctx = CGContext(data: &buf, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: cs, bitmapInfo: info) else {
            throw NSError(domain: "AlicePet.CoreMLScene", code: 4, userInfo: [NSLocalizedDescriptionKey: "无法光栅化输入图片"])
        }
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return buf
    }

    private static func makeNormalizedArray(rgba: [UInt8], width: Int, height: Int, dataType: MLMultiArrayDataType) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: [1, 3, NSNumber(value: height), NSNumber(value: width)], dataType: dataType)
        let hw = width * height
        if dataType == .float16 {
            let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<hw {
                ptr[i] = Float16(Float(rgba[i * 4]) / 255.0)
                ptr[hw + i] = Float16(Float(rgba[i * 4 + 1]) / 255.0)
                ptr[2 * hw + i] = Float16(Float(rgba[i * 4 + 2]) / 255.0)
            }
        } else {
            let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<hw {
                ptr[i] = Float(rgba[i * 4]) / 255.0
                ptr[hw + i] = Float(rgba[i * 4 + 1]) / 255.0
                ptr[2 * hw + i] = Float(rgba[i * 4 + 2]) / 255.0
            }
        }
        return arr
    }

    private static func savePNG(cgImage: CGImage, to url: URL) throws {
        let rep = NSBitmapImageRep(cgImage: cgImage)
        guard let data = rep.representation(using: .png, properties: [:]) else {
            throw NSError(domain: "AlicePet.CoreMLScene", code: 5, userInfo: [NSLocalizedDescriptionKey: "无法编码 bg.png"])
        }
        try data.write(to: url, options: .atomic)
    }

    private static func parseFunctionSize(_ name: String) -> (Int, Int)? {
        guard name.hasPrefix("res_") else { return nil }
        let parts = name.dropFirst(4).split(separator: "x").compactMap { Int($0) }
        guard parts.count == 2, parts[0] > 0, parts[1] > 0 else { return nil }
        return (parts[0], parts[1])
    }
}

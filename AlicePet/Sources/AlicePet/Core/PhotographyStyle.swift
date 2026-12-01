import CoreGraphics
import Foundation
import Metal
import simd

/// Daily one-click photography & anime compositing presets (zero GPU/VRAM cost when `.off`).
enum PhotographyPreset: String, CaseIterable {
    case off = "off"
    case animeGlow = "anime_glow"
    case cinemaPortrait = "cinema_portrait"
    case filmAfternoon = "film_afternoon"

    var displayTitle: String {
        switch self {
        case .off: return "原画直出（关闭）"
        case .animeGlow: return "番剧透光（环境融合 + 边缘光）"
        case .cinemaPortrait: return "电影特写（大景深 + 暖金彩条炫光）"
        case .filmAfternoon: return "胶片午后（暖调柔光 + 细颗粒）"
        }
    }

    var params: PhotographyParams {
        switch self {
        case .off:
            return PhotographyParams()
        case .animeGlow:
            return PhotographyParams(
                bloomIntensity: 0.24,
                bloomThreshold: 0.78,
                depthRimStrength: 0.34,
                lightWrapStrength: 0.36,
                dofStrength: 0.14,
                warmGoldStreakStrength: 0.14,
                lowAngleFlareStrength: 0.12,
                grainStrength: 0.0,
                vignetteStrength: 0.08,
                warmth: 0.03,
                agxBlend: 0.45,
                autoEnvHarmony: 0.65
            )
        case .cinemaPortrait:
            return PhotographyParams(
                bloomIntensity: 0.32,
                bloomThreshold: 0.72,
                depthRimStrength: 0.30,
                lightWrapStrength: 0.40,
                dofStrength: 0.88,
                warmGoldStreakStrength: 0.46,
                lowAngleFlareStrength: 0.42,
                grainStrength: 0.012,
                vignetteStrength: 0.18,
                warmth: 0.06,
                agxBlend: 0.72,
                autoEnvHarmony: 0.70
            )
        case .filmAfternoon:
            return PhotographyParams(
                bloomIntensity: 0.28,
                bloomThreshold: 0.74,
                depthRimStrength: 0.22,
                lightWrapStrength: 0.32,
                dofStrength: 0.38,
                warmGoldStreakStrength: 0.26,
                lowAngleFlareStrength: 0.24,
                grainStrength: 0.022,
                vignetteStrength: 0.20,
                warmth: 0.16,
                agxBlend: 0.80,
                autoEnvHarmony: 0.75
            )
        }
    }
}

struct PhotographyParams {
    var bloomIntensity: Float = 0.0
    var bloomThreshold: Float = 0.85
    var depthRimStrength: Float = 0.0
    var lightWrapStrength: Float = 0.0
    var dofStrength: Float = 0.0
    var warmGoldStreakStrength: Float = 0.0
    var lowAngleFlareStrength: Float = 0.0
    var grainStrength: Float = 0.0
    var vignetteStrength: Float = 0.0
    var warmth: Float = 0.0
    var agxBlend: Float = 0.0
    var autoEnvHarmony: Float = 0.0
}

/// Extracted once per Picture-World background image (16x16 downsample, 0 ms/frame at runtime)
/// so the VRM's ambient & key lighting automatically harmonizes with the room's color temperature.
struct EnvironmentColorPalette: Equatable {
    var skyTint: SIMD3<Float>
    var groundTint: SIMD3<Float>
    var keyTint: SIMD3<Float>

    static func extract(from cgImage: CGImage) -> EnvironmentColorPalette? {
        let size = 16
        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &pixels,
            width: size,
            height: size,
            bitsPerComponent: 8,
            bytesPerRow: size * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return nil
        }
        ctx.interpolationQuality = .medium
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: size, height: size))

        var skySum = SIMD3<Float>.zero
        var skyW: Float = 0
        var groundSum = SIMD3<Float>.zero
        var groundW: Float = 0
        var brightSum = SIMD3<Float>.zero
        var brightW: Float = 0

        for y in 0..<size {
            for x in 0..<size {
                let idx = (y * size + x) * 4
                let r = Float(pixels[idx]) / 255.0
                let g = Float(pixels[idx + 1]) / 255.0
                let b = Float(pixels[idx + 2]) / 255.0
                let rgb = SIMD3<Float>(r, g, b)
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

                if y < size / 2 {
                    skySum += rgb
                    skyW += 1
                } else {
                    groundSum += rgb
                    groundW += 1
                }
                let bw = max(luma - 0.35, 0.05)
                brightSum += rgb * bw
                brightW += bw
            }
        }

        let avgSky = skySum / max(skyW, 1)
        let avgGround = groundSum / max(groundW, 1)
        let avgKey = brightSum / max(brightW, 1e-4)

        // Keep tints normalized and clean so skin never turns muddy or over-tinted
        func normalizeTint(_ c: SIMD3<Float>, floorMin: Float) -> SIMD3<Float> {
            let maxC = max(c.x, max(c.y, max(c.z, 0.001)))
            let chroma = c / maxC
            return simd_mix(SIMD3<Float>(repeating: 1.0), chroma, SIMD3<Float>(repeating: 0.55)) * max(floorMin, min(1.0, maxC * 1.15))
        }

        return EnvironmentColorPalette(
            skyTint: normalizeTint(avgSky, floorMin: 0.72),
            groundTint: normalizeTint(avgGround, floorMin: 0.65),
            keyTint: normalizeTint(avgKey, floorMin: 0.85)
        )
    }
}

/// Discovers and loads standard Adobe / DaVinci / After Effects `.cube` 3D LUT files into Metal 3D textures.
enum CubeLUTLoader {
    static func discoverLUTs() -> [URL] {
        let dirs: [URL] = [
            AppPaths.primaryWorkspaceRoot().appendingPathComponent("luts", isDirectory: true),
            AppPaths.applicationSupportRoot.appendingPathComponent("luts", isDirectory: true),
        ]

        var found: [URL] = []
        var seen = Set<String>()
        for dir in dirs where FileManager.default.fileExists(atPath: dir.path) {
            let items = (try? FileManager.default.contentsOfDirectory(
                at: dir,
                includingPropertiesForKeys: nil,
                options: [.skipsHiddenFiles]
            )) ?? []
            for item in items where item.pathExtension.lowercased() == "cube" {
                let key = item.lastPathComponent.lowercased()
                if !seen.contains(key) {
                    seen.insert(key)
                    found.append(item)
                }
            }
        }
        return found.sorted { $0.lastPathComponent.localizedCaseInsensitiveCompare($1.lastPathComponent) == .orderedAscending }
    }

    static func loadMetalTexture(from url: URL, device: MTLDevice) -> MTLTexture? {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        var size = 0
        var entries: [Float] = []

        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") || line.hasPrefix("TITLE") || line.hasPrefix("DOMAIN_") {
                continue
            }
            if line.hasPrefix("LUT_3D_SIZE") {
                let parts = line.split(whereSeparator: \.isWhitespace)
                if parts.count >= 2, let n = Int(parts[1]), n >= 2, n <= 65 {
                    size = n
                    entries.reserveCapacity(n * n * n * 4)
                }
                continue
            }
            let parts = line.split(whereSeparator: \.isWhitespace)
            if parts.count >= 3,
               let r = Float(parts[0]),
               let g = Float(parts[1]),
               let b = Float(parts[2]) {
                entries.append(max(0, min(1, r)))
                entries.append(max(0, min(1, g)))
                entries.append(max(0, min(1, b)))
                entries.append(1.0)
            }
        }

        let expectedCount = size * size * size * 4
        guard size >= 2, entries.count == expectedCount else { return nil }

        let desc = MTLTextureDescriptor()
        desc.textureType = .type3D
        desc.pixelFormat = .rgba32Float
        desc.width = size
        desc.height = size
        desc.depth = size
        desc.usage = [.shaderRead]
        desc.storageMode = .shared

        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        let bytesPerRow = size * 4 * MemoryLayout<Float>.stride
        let bytesPerImage = bytesPerRow * size
        entries.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            tex.replace(
                region: MTLRegionMake3D(0, 0, 0, size, size, size),
                mipmapLevel: 0,
                slice: 0,
                withBytes: ptr,
                bytesPerRow: bytesPerRow,
                bytesPerImage: bytesPerImage
            )
        }
        return tex
    }
}

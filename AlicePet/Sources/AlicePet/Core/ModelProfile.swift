import Foundation
import VRMMetalKit
import simd

struct HairBoneAdjustment: Codable {
    let nodeName: String
    let axis: [Float]
    let angleRad: Float

    var normalizedAxis: SIMD3<Float> {
        guard axis.count == 3 else { return SIMD3<Float>(0, 0, 1) }
        let v = SIMD3<Float>(axis[0], axis[1], axis[2])
        let len = simd_length(v)
        return len > 1e-5 ? (v / len) : SIMD3<Float>(0, 0, 1)
    }
}

struct OutfitMorphBinding: Codable {
    let morphName: String
    let onWeight: Float
    let offWeight: Float
}

struct OutfitToggleRule: Codable {
    let id: String
    let title: String
    let nodeName: String?
    let morphs: [OutfitMorphBinding]?
}

/// Externalized per-model adaptation profile (loaded from `profiles/*.json`).
/// Keeps model-specific node names, morph rules, skirt IK clearance, SpringBone collider
/// filters, and posture overrides out of Swift code so any generic VRM loads cleanly.
struct ModelProfile: Codable {
    let id: String
    let displayName: String
    let modelNameHints: [String]
    let assetsFolderRelative: String?
    let outfitNodeNames: [String]
    let outfitMorphNames: [String]
    let outfitToggles: [OutfitToggleRule]?
    let hairStyles: [String: [HairBoneAdjustment]]
    let bookPropOffset: [Float]?
    let bookTiltRad: Float?
    /// Optional flared-skirt clearance cone multiplier for ArmIK (nil = standard anatomical hips).
    let skirtClearanceScale: Float?
    /// Optional flag to filter synthetic hand/forearm SpringBone colliders (for wide flared skirts).
    let filterHandSpringColliders: Bool?
    /// Optional `[spine, chest, head]` pitch offsets (radians) when seated on a Picture-World anchor.
    let seatedUprightPitchRad: [Float]?
    /// Optional display titles for VRM custom expressions (e.g. Booth author FaceEmotes).
    let customExpressionTitles: [String: String]?

    var resolvedOutfitToggles: [OutfitToggleRule] {
        outfitToggles ?? []
    }

    var shouldFilterHandSpringColliders: Bool {
        filterHandSpringColliders ?? false
    }

    var seatedUprightAdjustments: [(VRMHumanoidBone, Float)] {
        guard let arr = seatedUprightPitchRad, arr.count == 3 else { return [] }
        return [
            (.spine, arr[0]),
            (.chest, arr[1]),
            (.head, arr[2]),
        ]
    }

    var hasCustomOutfits: Bool {
        !resolvedOutfitToggles.isEmpty || !outfitNodeNames.isEmpty || !outfitMorphNames.isEmpty
    }

    var bookBasePosition: SIMD3<Float> {
        guard let arr = bookPropOffset, arr.count == 3 else {
            return SIMD3<Float>(0.0, 0.90, 0.31)
        }
        return SIMD3<Float>(arr[0], arr[1], arr[2])
    }

    var bookBaseTilt: Float {
        bookTiltRad ?? 0.46
    }

    static let generic = ModelProfile(
        id: "generic",
        displayName: "Generic VRM",
        modelNameHints: [],
        assetsFolderRelative: nil,
        outfitNodeNames: [],
        outfitMorphNames: [],
        outfitToggles: nil,
        hairStyles: [:],
        bookPropOffset: nil,
        bookTiltRad: nil,
        skirtClearanceScale: nil,
        filterHandSpringColliders: nil,
        seatedUprightPitchRad: nil,
        customExpressionTitles: nil
    )

    static func resolve(forModelName modelName: String?, fileURL: URL) -> ModelProfile {
        let candidates = locateProfileDirectories(near: fileURL)
        let haystack = "\(modelName ?? "") \(fileURL.lastPathComponent)".lowercased()
        let fm = FileManager.default

        for dir in candidates {
            guard let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else {
                continue
            }
            for file in files where file.pathExtension.lowercased() == "json" {
                guard let data = try? Data(contentsOf: file),
                      let profile = try? JSONDecoder().decode(ModelProfile.self, from: data) else {
                    continue
                }
                if profile.modelNameHints.contains(where: { haystack.contains($0.lowercased()) }) {
                    AppLogger.shared.info("Profile", "Matched model profile '\(profile.id)' from \(file.path)")
                    return profile
                }
            }
        }

        AppLogger.shared.info("Profile", "Using generic VRM profile for '\(modelName ?? fileURL.lastPathComponent)'")
        return .generic
    }

    private static func locateProfileDirectories(near modelURL: URL) -> [URL] {
        var dirs: [URL] = []
        let modelParent = modelURL.deletingLastPathComponent()
        dirs.append(modelParent.appendingPathComponent("profiles", isDirectory: true))
        dirs.append(modelParent.deletingLastPathComponent().appendingPathComponent("profiles", isDirectory: true))
        for root in AppPaths.workspaceCandidates() {
            dirs.append(root.appendingPathComponent("profiles", isDirectory: true))
        }
        dirs.append(AppPaths.applicationSupportRoot.appendingPathComponent("profiles", isDirectory: true))
        return dirs
    }
}

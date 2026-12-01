import Foundation
import VRMMetalKit
import simd

/// Model-agnostic SpringBone anti-clipping setup leveraging `VRMMetalKit`'s GPU collider system:
/// 1. Injects a floor-plane collider (`VRMColliderShape.plane`) so long hair, skirts, and coats
///    never clip through the ground when standing, sitting, crouching, or lying prone.
/// 2. Automatically estimates flared-skirt width from lower-body spring chains when the active
///    `ModelProfile` does not specify an explicit `skirtClearanceScale`.
/// 3. Respects profile-driven or auto-detected flared-skirt hand collider filtering while keeping
///    `VRMMetalKit`'s built-in `SpringBoneColliderAugmentor` torso/head/leg capsules intact.
@MainActor
enum AutoColliderBuilder {
    struct Result {
        let injectedFloorPlane: Bool
        let filteredHandColliders: Int
        let skirtClearanceScale: Float
        let detectedSkirtRadiusMeters: Float
    }

    static func configure(
        model: VRMModel,
        profile: ModelProfile,
        minBounds: SIMD3<Float>,
        maxBounds: SIMD3<Float>
    ) -> Result {
        let height = max(maxBounds.y - minBounds.y, 0.5)
        model.updateNodeTransforms()

        var detectedSkirtRadius: Float = 0.0
        var injectedFloor = false
        var filteredHands = 0

        if var sb = model.springBone {
            // 1. Estimate flared-skirt horizontal radius from spring joints in the hip-to-knee band
            let bandMinY = minBounds.y + height * 0.30
            let bandMaxY = minBounds.y + height * 0.56
            let centerX = (minBounds.x + maxBounds.x) * 0.5
            let centerZ = (minBounds.z + maxBounds.z) * 0.5

            for spring in sb.springs {
                let lowerName = (spring.name ?? "").lowercased()
                let isHairNamed = lowerName.contains("hair") || lowerName.contains("bang") || lowerName.contains("tail")
                if isHairNamed { continue }
                for joint in spring.joints {
                    guard joint.node >= 0, joint.node < model.nodes.count else { continue }
                    let pos = SIMD3<Float>(
                        model.nodes[joint.node].worldMatrix.columns.3.x,
                        model.nodes[joint.node].worldMatrix.columns.3.y,
                        model.nodes[joint.node].worldMatrix.columns.3.z
                    )
                    if pos.y >= bandMinY && pos.y <= bandMaxY {
                        let r = hypot(pos.x - centerX, pos.z - centerZ)
                        if r > detectedSkirtRadius {
                            detectedSkirtRadius = r
                        }
                    }
                }
            }

            // 2. Inject floor plane collider on model root (keeps long hair/skirts above floor)
            // Guard against exceeding VRMMetalKit's 31-group bitmask limit.
            let rootIdx = findFloorAnchorNode(in: model)
            let alreadyHasFloor = sb.colliderGroups.contains { $0.name == "AlicePet_FloorPlane" }
            if !alreadyHasFloor,
               let rootIdx,
               !sb.springs.isEmpty,
               sb.colliderGroups.count < 30 {
                // Convert floor Y (minBounds.y + 0.015m) into root node local space
                let rootWorldY = model.nodes[rootIdx].worldMatrix.columns.3.y
                let localFloorY = (minBounds.y + 0.015) - rootWorldY
                let planeCollider = VRMCollider(
                    node: rootIdx,
                    shape: .plane(
                        offset: SIMD3<Float>(0, localFloorY, 0),
                        normal: SIMD3<Float>(0, 1, 0)
                    )
                )
                let colliderIdx = sb.colliders.count
                sb.colliders.append(planeCollider)

                let groupIdx = sb.colliderGroups.count
                sb.colliderGroups.append(
                    VRMColliderGroup(name: "AlicePet_FloorPlane", colliders: [colliderIdx])
                )
                for i in sb.springs.indices {
                    if !sb.springs[i].colliderGroups.contains(groupIdx) {
                        sb.springs[i].colliderGroups.append(groupIdx)
                    }
                }
                injectedFloor = true
            }

            // 3. Filter synthetic hand/forearm colliders for flared skirts so palms don't hook the hem
            let hasWideFlaredSkirt = detectedSkirtRadius > 0.22
            let shouldFilterHands = profile.filterHandSpringColliders ?? hasWideFlaredSkirt
            if shouldFilterHands,
               let humanoid = model.humanoid,
               !sb.syntheticColliders.isEmpty {
                let excludedArmNodes = Set(
                    [VRMHumanoidBone.leftHand, .rightHand, .leftLowerArm, .rightLowerArm]
                        .compactMap { humanoid.getBoneNode($0) }
                )
                let beforeCount = sb.syntheticColliders.count
                sb.syntheticColliders.removeAll { excludedArmNodes.contains($0.node) }
                filteredHands = beforeCount - sb.syntheticColliders.count
            }

            model.springBone = sb
        }

        // Resolve ArmIK skirt clearance scale: profile override > auto-measured skirt flare > 0
        let resolvedSkirtScale: Float
        if let overrideScale = profile.skirtClearanceScale, overrideScale > 0 {
            resolvedSkirtScale = overrideScale
        } else if detectedSkirtRadius > 0.19 {
            let t = min(max((detectedSkirtRadius - 0.19) / 0.14, 0.0), 1.0)
            resolvedSkirtScale = t * 0.90
        } else {
            resolvedSkirtScale = 0.0
        }

        AppLogger.shared.info(
            "Physics",
            String(
                format: "AutoCollider (profile=%@): floorPlane=%@ filteredHandColliders=%d skirtRadius=%.2fm armClearance=%.2f",
                profile.id,
                injectedFloor ? "yes" : "no",
                filteredHands,
                detectedSkirtRadius,
                resolvedSkirtScale
            )
        )
        return Result(
            injectedFloorPlane: injectedFloor,
            filteredHandColliders: filteredHands,
            skirtClearanceScale: resolvedSkirtScale,
            detectedSkirtRadiusMeters: detectedSkirtRadius
        )
    }

    /// Picks a stable non-moving floor anchor node (model root above hips) for the ground plane.
    private static func findFloorAnchorNode(in model: VRMModel) -> Int? {
        guard !model.nodes.isEmpty else { return nil }
        let hipsIdx = model.humanoid?.getBoneNode(.hips)
        // Prefer a root node (parent == nil) that isn't hips itself so sitting/crouching doesn't sink the floor
        if let root = model.nodes.indices.first(where: { model.nodes[$0].parent == nil && $0 != hipsIdx }) {
            return root
        }
        return nil
    }
}

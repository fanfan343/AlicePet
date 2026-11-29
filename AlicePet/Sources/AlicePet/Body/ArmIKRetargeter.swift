import Foundation
import VRMMetalKit
import simd

/// Universal proportional 2-Bone Arm IK & torso/head anti-clipping solver for VMC bone streams.
///
/// Adapts adult-proportion motion capture / generative skeletons (e.g. ARDY Core27) to narrower
/// anime VRM proportions without arm crossing, chest clipping, or face penetration.
/// Activates automatically only when the incoming VMC frame carries valid FK joint positions
/// (so rotation-only VMC senders like MediaPipe / Waidayo remain untouched).
@MainActor
enum ArmIKRetargeter {
    struct ArmDiagnostics {
        let side: String
        let targetShiftCm: Float
        let clippedAdjusted: Bool
    }

    /// Applies proportional 2-Bone Arm IK and anti-clipping onto `model` after `VMCDriver.apply`.
    /// Returns diagnostics for the left/right arms when IK ran, or empty if the frame has no FK positions.
    @discardableResult
    static func apply(
        to model: VRMModel,
        frame: VMCFrame,
        convention: VMCCoordinateConvention,
        skirtClearanceScale: Float? = nil
    ) -> [ArmDiagnostics] {
        guard let humanoid = model.humanoid else { return [] }

        // Require source FK positions for both arms (non-zero arm length guards against rotation-only streams)
        guard let srcLS = srcPos(.leftUpperArm, in: frame, convention: convention),
              let srcLE = srcPos(.leftLowerArm, in: frame, convention: convention),
              let srcLH = srcPos(.leftHand, in: frame, convention: convention),
              let srcRS = srcPos(.rightUpperArm, in: frame, convention: convention),
              let srcRE = srcPos(.rightLowerArm, in: frame, convention: convention),
              let srcRH = srcPos(.rightHand, in: frame, convention: convention) else {
            return []
        }

        let srcLeftLen = simd_length(srcLE - srcLS) + simd_length(srcLH - srcLE)
        let srcRightLen = simd_length(srcRE - srcRS) + simd_length(srcRH - srcRE)
        guard srcLeftLen > 0.10, srcRightLen > 0.10 else { return [] }

        // Resolve target VRM humanoid arm chains
        guard let lUpper = node(.leftUpperArm, humanoid: humanoid, model: model),
              let lLower = node(.leftLowerArm, humanoid: humanoid, model: model),
              let lHand = node(.leftHand, humanoid: humanoid, model: model),
              let rUpper = node(.rightUpperArm, humanoid: humanoid, model: model),
              let rLower = node(.rightLowerArm, humanoid: humanoid, model: model),
              let rHand = node(.rightHand, humanoid: humanoid, model: model) else {
            return []
        }

        // Ensure world matrices reflect the FK pose just written by VMCDriver
        updateRootWorldTransforms(of: model)

        let pLS = lUpper.worldPosition
        let pLE = lLower.worldPosition
        let pLH = lHand.worldPosition
        let pRS = rUpper.worldPosition
        let pRE = rLower.worldPosition
        let pRH = rHand.worldPosition

        let tgtL1 = simd_length(pLE - pLS)
        let tgtL2 = simd_length(pLH - pLE)
        let tgtR1 = simd_length(pRE - pRS)
        let tgtR2 = simd_length(pRH - pRE)
        guard tgtL1 > 0.02, tgtL2 > 0.02, tgtR1 > 0.02, tgtR2 > 0.02 else { return [] }

        let srcMid = 0.5 * (srcLS + srcRS)
        let tgtMid = 0.5 * (pLS + pRS)
        let srcShoulderSpan = simd_length(srcLS - srcRS)
        let tgtShoulderSpan = simd_length(pLS - pRS)
        guard srcShoulderSpan > 0.05, tgtShoulderSpan > 0.04 else { return [] }

        let srcHalfShoulder = 0.5 * srcShoulderSpan
        let tgtHalfShoulder = 0.5 * tgtShoulderSpan
        let srcLeftAxis = safeNormalize(srcLS - srcRS, fallback: SIMD3<Float>(1, 0, 0))
        let tgtLeftAxis = safeNormalize(pLS - pRS, fallback: SIMD3<Float>(1, 0, 0))

        // Estimate torso up & forward axes in target model space for anatomical pole fallbacks and capsules
        let hipsPos = node(.hips, humanoid: humanoid, model: model)?.worldPosition
            ?? (tgtMid - SIMD3<Float>(0, tgtShoulderSpan * 1.8, 0))
        let neckPos = node(.neck, humanoid: humanoid, model: model)?.worldPosition
            ?? (tgtMid + SIMD3<Float>(0, tgtShoulderSpan * 0.25, 0))
        let headPos = node(.head, humanoid: humanoid, model: model)?.worldPosition
            ?? (neckPos + SIMD3<Float>(0, tgtShoulderSpan * 0.35, 0))

        let torsoUp = safeNormalize(neckPos - hipsPos, fallback: SIMD3<Float>(0, 1, 0))
        let torsoFwd = safeNormalize(simd_cross(tgtLeftAxis, torsoUp), fallback: SIMD3<Float>(0, 0, 1))

        // Dynamic body collision primitives scaled proportionally to the loaded VRM.
        // Flared-skirt clearance cone is opt-in via ModelProfile.skirtClearanceScale so
        // non-skirt VRMs never experience an invisible air-wall beside the hips.
        let torsoCapsuleStart = hipsPos + torsoUp * (tgtHalfShoulder * 0.35)
        let torsoCapsuleEnd = neckPos - torsoUp * (tgtHalfShoulder * 0.15)
        let torsoRadius = max(0.075, tgtHalfShoulder * 0.88)

        let skirtConeTop = hipsPos + torsoUp * 0.02
        let skirtConeBottom = hipsPos - torsoUp * max(0.32, (tgtL1 + tgtL2) * 0.85)
        let skirtTopRadius = torsoRadius * 1.12
        let skirtBottomRadius: Float? = skirtClearanceScale.flatMap { scale in
            scale > 0.01 ? max(0.18, torsoRadius * scale) : nil
        }

        let headRadius = max(0.105, tgtHalfShoulder * 1.15)
        let headCenter = headPos + torsoUp * (headRadius * 0.72)

        // Compute proportional world hand targets (lateral midline-preserving inside shoulder width,
        // arm-length scaled outside shoulder width and along vertical/depth axes)
        let leftArmScale = (tgtL1 + tgtL2) / srcLeftLen
        let rightArmScale = (tgtR1 + tgtR2) / srcRightLen

        var targetLH = mapHandTarget(
            srcHand: srcLH,
            srcShoulder: srcLS,
            srcMid: srcMid,
            srcHalfShoulder: srcHalfShoulder,
            srcLeftAxis: srcLeftAxis,
            tgtShoulder: pLS,
            tgtMid: tgtMid,
            tgtHalfShoulder: tgtHalfShoulder,
            tgtLeftAxis: tgtLeftAxis,
            armScale: leftArmScale
        )
        var targetRH = mapHandTarget(
            srcHand: srcRH,
            srcShoulder: srcRS,
            srcMid: srcMid,
            srcHalfShoulder: srcHalfShoulder,
            srcLeftAxis: srcLeftAxis,
            tgtShoulder: pRS,
            tgtMid: tgtMid,
            tgtHalfShoulder: tgtHalfShoulder,
            tgtLeftAxis: tgtLeftAxis,
            armScale: rightArmScale
        )

        // Push hand targets outside torso capsule, flared skirt cone, & head sphere
        let handClearance: Float = 0.032
        let (lh1, lhClip1) = pushOutOfCapsule(
            point: targetLH,
            segA: torsoCapsuleStart,
            segB: torsoCapsuleEnd,
            radius: torsoRadius + handClearance,
            preferredOutward: safeNormalize(tgtLeftAxis * 0.35 + torsoFwd * 0.94, fallback: torsoFwd)
        )
        let (lh1b, lhClipSkirt): (SIMD3<Float>, Bool)
        if let skirtBottomRadius {
            (lh1b, lhClipSkirt) = pushOutOfTaperedCone(
                point: lh1,
                top: skirtConeTop,
                bottom: skirtConeBottom,
                topRadius: skirtTopRadius + handClearance,
                bottomRadius: skirtBottomRadius + handClearance,
                preferredOutward: safeNormalize(tgtLeftAxis * 0.85 + torsoFwd * 0.52, fallback: tgtLeftAxis)
            )
        } else {
            (lh1b, lhClipSkirt) = (lh1, false)
        }
        let (lh2, lhClip2) = pushOutOfSphere(
            point: lh1b,
            center: headCenter,
            radius: headRadius + handClearance,
            preferredOutward: safeNormalize(tgtLeftAxis * 0.5 + torsoFwd * 0.86, fallback: torsoFwd)
        )
        targetLH = lh2

        let (rh1, rhClip1) = pushOutOfCapsule(
            point: targetRH,
            segA: torsoCapsuleStart,
            segB: torsoCapsuleEnd,
            radius: torsoRadius + handClearance,
            preferredOutward: safeNormalize(-tgtLeftAxis * 0.35 + torsoFwd * 0.94, fallback: torsoFwd)
        )
        let (rh1b, rhClipSkirt): (SIMD3<Float>, Bool)
        if let skirtBottomRadius {
            (rh1b, rhClipSkirt) = pushOutOfTaperedCone(
                point: rh1,
                top: skirtConeTop,
                bottom: skirtConeBottom,
                topRadius: skirtTopRadius + handClearance,
                bottomRadius: skirtBottomRadius + handClearance,
                preferredOutward: safeNormalize(-tgtLeftAxis * 0.85 + torsoFwd * 0.52, fallback: -tgtLeftAxis)
            )
        } else {
            (rh1b, rhClipSkirt) = (rh1, false)
        }
        let (rh2, rhClip2) = pushOutOfSphere(
            point: rh1b,
            center: headCenter,
            radius: headRadius + handClearance,
            preferredOutward: safeNormalize(-tgtLeftAxis * 0.5 + torsoFwd * 0.86, fallback: torsoFwd)
        )
        targetRH = rh2

        // Prevent left/right hands from crossing or interpenetrating during claps & close gestures.
        // Note: `targetLH/RH` are WRIST joints; each palm+fingers extends ~7-8cm inward when angled
        // toward midline, so wrists need ~9.5cm signed lateral separation to let palms kiss cleanly
        // without X-crossing through each other.
        let srcLatSep = simd_dot(srcLH - srcRH, srcLeftAxis)
        var handsSeparated = false
        let handVec = targetLH - targetRH
        let curLatSep = simd_dot(handVec, tgtLeftAxis)
        let handDY = abs(simd_dot(handVec, torsoUp))
        let handDZ = abs(simd_dot(handVec, torsoFwd))

        if srcLatSep >= -0.025 && handDY < 0.16 && handDZ < 0.16 {
            // Non-crossing palm-aware clap separation along the canonical shoulder axis (+tgtLeftAxis)
            let minClapWristSep: Float = max(0.112, tgtHalfShoulder * 1.68)
            if curLatSep < minClapWristSep {
                let push = 0.5 * (minClapWristSep - curLatSep)
                targetLH += tgtLeftAxis * push
                targetRH -= tgtLeftAxis * push
                handsSeparated = true
            }
        } else {
            let minHandSeparation: Float = 0.060
            let handDist = simd_length(handVec)
            if handDist < minHandSeparation {
                let sepDir = (handDist > 1e-4) ? (handVec / handDist) : tgtLeftAxis
                let push = 0.5 * (minHandSeparation - handDist)
                targetLH += sepDir * push
                targetRH -= sepDir * push
                handsSeparated = true
            }
        }

        // Solve Left & Right 2-Bone IK chains while preserving FK axial twist and wrist orientation
        let leftDiag = solveArmChain(
            side: "Left",
            isLeft: true,
            upperNode: lUpper,
            lowerNode: lLower,
            handNode: lHand,
            l1: tgtL1,
            l2: tgtL2,
            targetHandPos: targetLH,
            srcElbowOffset: srcLE - srcLS,
            torsoCapsuleA: torsoCapsuleStart,
            torsoCapsuleB: torsoCapsuleEnd,
            torsoRadius: torsoRadius,
            tgtLeftAxis: tgtLeftAxis,
            torsoUp: torsoUp,
            torsoFwd: torsoFwd,
            hadTargetClip: lhClip1 || lhClipSkirt || lhClip2 || handsSeparated
        )
        let rightDiag = solveArmChain(
            side: "Right",
            isLeft: false,
            upperNode: rUpper,
            lowerNode: rLower,
            handNode: rHand,
            l1: tgtR1,
            l2: tgtR2,
            targetHandPos: targetRH,
            srcElbowOffset: srcRE - srcRS,
            torsoCapsuleA: torsoCapsuleStart,
            torsoCapsuleB: torsoCapsuleEnd,
            torsoRadius: torsoRadius,
            tgtLeftAxis: tgtLeftAxis,
            torsoUp: torsoUp,
            torsoFwd: torsoFwd,
            hadTargetClip: rhClip1 || rhClipSkirt || rhClip2 || handsSeparated
        )

        updateRootWorldTransforms(of: model)
        return [leftDiag, rightDiag]
    }

    // MARK: - Proportional Mapping

    private static func mapHandTarget(
        srcHand: SIMD3<Float>,
        srcShoulder: SIMD3<Float>,
        srcMid: SIMD3<Float>,
        srcHalfShoulder: Float,
        srcLeftAxis: SIMD3<Float>,
        tgtShoulder: SIMD3<Float>,
        tgtMid: SIMD3<Float>,
        tgtHalfShoulder: Float,
        tgtLeftAxis: SIMD3<Float>,
        armScale: Float
    ) -> SIMD3<Float> {
        let srcRelMid = srcHand - srcMid
        let srcLat = simd_dot(srcRelMid, srcLeftAxis)

        // Inside shoulder width: scale by shoulder width ratio so midline gestures (claps, chest touches)
        // never overshoot/cross on narrow-shoulder anime rigs. Outside shoulder width: scale by arm length.
        let absLat = abs(srcLat)
        let signLat: Float = (srcLat >= 0) ? 1.0 : -1.0
        let tgtLat: Float
        if absLat <= srcHalfShoulder {
            tgtLat = srcLat * (tgtHalfShoulder / srcHalfShoulder)
        } else {
            tgtLat = signLat * (tgtHalfShoulder + (absLat - srcHalfShoulder) * armScale)
        }

        // Preserve non-lateral (vertical + front/back) shoulder-relative vector aligned to target shoulder axis
        let srcRelShoulder = srcHand - srcShoulder
        let srcPerp = srcRelShoulder - simd_dot(srcRelShoulder, srcLeftAxis) * srcLeftAxis
        let alignQ = quatFromTo(srcLeftAxis, tgtLeftAxis)
        let alignedPerp = alignQ.act(srcPerp)
        let tgtShoulderPerp = (tgtShoulder - tgtMid) - simd_dot(tgtShoulder - tgtMid, tgtLeftAxis) * tgtLeftAxis

        return tgtMid + tgtLeftAxis * tgtLat + tgtShoulderPerp + alignedPerp * armScale
    }
}

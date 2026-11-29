import Foundation
import VRMMetalKit
import simd

extension ArmIKRetargeter {
    // MARK: - Analytic 2-Bone IK Chain Solver

    static func solveArmChain(
        side: String,
        isLeft: Bool,
        upperNode: VRMNode,
        lowerNode: VRMNode,
        handNode: VRMNode,
        l1: Float,
        l2: Float,
        targetHandPos: SIMD3<Float>,
        srcElbowOffset: SIMD3<Float>,
        torsoCapsuleA: SIMD3<Float>,
        torsoCapsuleB: SIMD3<Float>,
        torsoRadius: Float,
        tgtLeftAxis: SIMD3<Float>,
        torsoUp: SIMD3<Float>,
        torsoFwd: SIMD3<Float>,
        hadTargetClip: Bool
    ) -> ArmDiagnostics {
        let pS = upperNode.worldPosition
        let pEFk = lowerNode.worldPosition
        let pHFk = handNode.worldPosition
        let fkHandWorldRot = worldRotation(of: handNode)

        let rawVec = targetHandPos - pS
        let rawDist = simd_length(rawVec)
        let minReach = max(abs(l1 - l2) + 0.015, 0.04)
        let maxReach = (l1 + l2) * 0.995
        let targetDir = safeNormalize(rawVec, fallback: safeNormalize(pHFk - pS, fallback: isLeft ? tgtLeftAxis : -tgtLeftAxis))
        let clampedDist = min(max(rawDist, minReach), maxReach)
        let pTarget = pS + targetDir * clampedDist

        let sideSign: Float = isLeft ? 1.0 : -1.0
        let anatomicalPole = safeNormalize(
            tgtLeftAxis * (sideSign * 0.55) - torsoFwd * 0.72 - torsoUp * 0.42,
            fallback: SIMD3<Float>(sideSign, -0.5, -0.7)
        )
        var poleDir = perpendicularUnit(pEFk - pS, to: targetDir)
            ?? perpendicularUnit(srcElbowOffset, to: targetDir)
            ?? perpendicularUnit(anatomicalPole, to: targetDir)
            ?? anatomicalPole

        var pEIk = solveElbowPosition(
            shoulder: pS,
            targetDir: targetDir,
            dist: clampedDist,
            l1: l1,
            l2: l2,
            poleDir: poleDir
        )

        let (pushedElbow, elbowClipped) = pushOutOfCapsule(
            point: pEIk,
            segA: torsoCapsuleA,
            segB: torsoCapsuleB,
            radius: torsoRadius + 0.022,
            preferredOutward: anatomicalPole
        )
        if elbowClipped, let adjustedPole = perpendicularUnit(pushedElbow - pS, to: targetDir) {
            poleDir = adjustedPole
            pEIk = solveElbowPosition(
                shoulder: pS,
                targetDir: targetDir,
                dist: clampedDist,
                l1: l1,
                l2: l2,
                poleDir: poleDir
            )
        }

        // 1. Apply minimal world-space swing onto UpperArm (preserves FK axial roll/twist)
        let uFk = safeNormalize(pEFk - pS, fallback: targetDir)
        let uIk = safeNormalize(pEIk - pS, fallback: targetDir)
        let qUpperSwing = quatFromTo(uFk, uIk)
        let upperParentRot = worldRotation(of: upperNode.parent)
        let upperWorldFk = simd_normalize(upperParentRot * upperNode.rotation)
        let upperWorldIk = simd_normalize(qUpperSwing * upperWorldFk)
        upperNode.rotation = simd_normalize(upperParentRot.inverse * upperWorldIk)
        upperNode.updateLocalMatrix()
        upperNode.updateWorldTransform()

        // 2. Apply minimal world-space swing onto LowerArm to land Hand exactly on pTarget
        let pECur = lowerNode.worldPosition
        let pHCur = handNode.worldPosition
        let fCur = safeNormalize(pHCur - pECur, fallback: targetDir)
        let fIk = safeNormalize(pTarget - pECur, fallback: targetDir)
        let qLowerSwing = quatFromTo(fCur, fIk)
        let lowerParentRot = worldRotation(of: lowerNode.parent)
        let lowerWorldCur = simd_normalize(lowerParentRot * lowerNode.rotation)
        let lowerWorldIk = simd_normalize(qLowerSwing * lowerWorldCur)
        lowerNode.rotation = simd_normalize(lowerParentRot.inverse * lowerWorldIk)
        lowerNode.updateLocalMatrix()
        lowerNode.updateWorldTransform()

        // 3. Anatomical Forearm-Twist Split + Wrist Joint Limits
        let identityQ = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let handParentRot = worldRotation(of: handNode.parent)
        var rawHandLocal = simd_normalize(handParentRot.inverse * fkHandWorldRot)
        if rawHandLocal.real < 0 { rawHandLocal = -rawHandLocal }

        let localArmAxis = safeNormalize(handNode.translation, fallback: SIMD3<Float>(isLeft ? -1 : 1, 0, 0))
        let (rawSwing, rawTwistAngle) = decomposeSwingTwist(rawHandLocal, axis: localArmAxis)

        let clampedTotalTwist = min(max(rawTwistAngle, -1.15), 1.15)
        let forearmTwistAngle = clampedTotalTwist * 0.55
        let wristTwistAngle = min(max(clampedTotalTwist * 0.45, -0.40), 0.40)

        if abs(forearmTwistAngle) > 0.005 {
            let qForearmTwist = simd_quatf(angle: forearmTwistAngle, axis: localArmAxis)
            lowerNode.rotation = simd_normalize(lowerNode.rotation * qForearmTwist)
            lowerNode.updateLocalMatrix()
            lowerNode.updateWorldTransform()
        }

        let dampedSwing = clampQuaternionAngle(
            simd_slerp(identityQ, rawSwing, 0.58),
            maxAngleRad: 24.0 * .pi / 180.0
        )
        let qWristTwist = simd_quatf(angle: wristTwistAngle, axis: localArmAxis)
        handNode.rotation = simd_normalize(dampedSwing * qWristTwist)
        handNode.updateLocalMatrix()
        handNode.updateWorldTransform()

        let shiftCm = simd_length(pTarget - pHFk) * 100.0
        return ArmDiagnostics(side: side, targetShiftCm: shiftCm, clippedAdjusted: hadTargetClip || elbowClipped)
    }

    private static func decomposeSwingTwist(_ qIn: simd_quatf, axis: SIMD3<Float>) -> (swing: simd_quatf, twistAngle: Float) {
        var q = simd_normalize(qIn)
        if q.real < 0 { q = -q }
        let proj = simd_dot(q.imag, axis) * axis
        let twistLenSq = simd_length_squared(proj) + q.real * q.real
        let twist: simd_quatf
        if twistLenSq > 1e-8 {
            let invLen = 1.0 / sqrt(twistLenSq)
            twist = simd_quatf(ix: proj.x * invLen, iy: proj.y * invLen, iz: proj.z * invLen, r: q.real * invLen)
        } else {
            twist = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        }
        let swing = simd_normalize(q * twist.inverse)
        let sinHalf = simd_dot(twist.imag, axis)
        let twistAngle = 2.0 * atan2(sinHalf, twist.real)
        return (swing, twistAngle)
    }

    private static func clampQuaternionAngle(_ qIn: simd_quatf, maxAngleRad: Float) -> simd_quatf {
        var q = simd_normalize(qIn)
        if q.real < 0 { q = -q }
        let halfAngle = acos(min(max(q.real, -1.0), 1.0))
        let angle = 2.0 * halfAngle
        guard angle > maxAngleRad, angle > 1e-5 else { return q }
        let sinHalf = sin(halfAngle)
        guard sinHalf > 1e-5 else { return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1) }
        let axis = q.imag / sinHalf
        return simd_quatf(angle: maxAngleRad, axis: axis)
    }

    static func pushOutOfTaperedCone(
        point: SIMD3<Float>,
        top: SIMD3<Float>,
        bottom: SIMD3<Float>,
        topRadius: Float,
        bottomRadius: Float,
        preferredOutward: SIMD3<Float>
    ) -> (SIMD3<Float>, Bool) {
        let ab = bottom - top
        let abLenSq = simd_length_squared(ab)
        guard abLenSq > 1e-6 else { return (point, false) }
        let rawT = simd_dot(point - top, ab) / abLenSq
        guard rawT >= -0.05 && rawT <= 1.08 else { return (point, false) }
        let t = min(max(rawT, 0.0), 1.0)
        let axisPt = top + ab * t
        let radiusAtT = topRadius + (bottomRadius - topRadius) * t
        let radial = point - axisPt
        let dist = simd_length(radial)
        guard dist < radiusAtT else { return (point, false) }
        let outDir = (dist > 1e-4) ? (radial / dist) : preferredOutward
        return (axisPt + outDir * radiusAtT, true)
    }

    private static func solveElbowPosition(
        shoulder: SIMD3<Float>,
        targetDir: SIMD3<Float>,
        dist: Float,
        l1: Float,
        l2: Float,
        poleDir: SIMD3<Float>
    ) -> SIMD3<Float> {
        let denom = max(2.0 * l1 * dist, 1e-5)
        let cosAlpha = min(max((l1 * l1 + dist * dist - l2 * l2) / denom, -1.0), 1.0)
        let sinAlpha = sqrt(max(0.0, 1.0 - cosAlpha * cosAlpha))
        return shoulder + targetDir * (l1 * cosAlpha) + poleDir * (l1 * sinAlpha)
    }

    // MARK: - Collision Helpers

    static func pushOutOfCapsule(
        point: SIMD3<Float>,
        segA: SIMD3<Float>,
        segB: SIMD3<Float>,
        radius: Float,
        preferredOutward: SIMD3<Float>
    ) -> (SIMD3<Float>, Bool) {
        let ab = segB - segA
        let abLenSq = simd_length_squared(ab)
        let t: Float = abLenSq > 1e-6 ? min(max(simd_dot(point - segA, ab) / abLenSq, 0.0), 1.0) : 0.0
        let closest = segA + ab * t
        let diff = point - closest
        let dist = simd_length(diff)
        guard dist < radius else { return (point, false) }
        let outDir = (dist > 1e-4) ? (diff / dist) : preferredOutward
        return (closest + outDir * radius, true)
    }

    static func pushOutOfSphere(
        point: SIMD3<Float>,
        center: SIMD3<Float>,
        radius: Float,
        preferredOutward: SIMD3<Float>
    ) -> (SIMD3<Float>, Bool) {
        let diff = point - center
        let dist = simd_length(diff)
        guard dist < radius else { return (point, false) }
        let outDir = (dist > 1e-4) ? (diff / dist) : preferredOutward
        return (center + outDir * radius, true)
    }

    // MARK: - Node & Quaternion Utilities

    static func srcPos(
        _ bone: VRMHumanoidBone,
        in frame: VMCFrame,
        convention: VMCCoordinateConvention
    ) -> SIMD3<Float>? {
        guard let tr = frame.bones[bone] else { return nil }
        return convention.convert(position: tr.position)
    }

    static func node(_ bone: VRMHumanoidBone, humanoid: VRMHumanoid, model: VRMModel) -> VRMNode? {
        guard let idx = humanoid.getBoneNode(bone), idx < model.nodes.count else { return nil }
        return model.nodes[idx]
    }

    static func updateRootWorldTransforms(of model: VRMModel) {
        for node in model.nodes where node.parent == nil {
            node.updateWorldTransform()
        }
    }

    static func worldRotation(of node: VRMNode?) -> simd_quatf {
        var rot = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var cursor = node
        while let current = cursor {
            rot = current.rotation * rot
            cursor = current.parent
        }
        return simd_normalize(rot)
    }

    static func safeNormalize(_ v: SIMD3<Float>, fallback: SIMD3<Float>) -> SIMD3<Float> {
        let len = simd_length(v)
        return len > 1e-5 ? (v / len) : simd_normalize(fallback)
    }

    static func perpendicularUnit(_ v: SIMD3<Float>, to axis: SIMD3<Float>) -> SIMD3<Float>? {
        let perp = v - simd_dot(v, axis) * axis
        let len = simd_length(perp)
        return len > 1e-4 ? (perp / len) : nil
    }

    static func quatFromTo(_ from: SIMD3<Float>, _ to: SIMD3<Float>) -> simd_quatf {
        let a = safeNormalize(from, fallback: SIMD3<Float>(1, 0, 0))
        let b = safeNormalize(to, fallback: a)
        let d = min(max(simd_dot(a, b), -1.0), 1.0)
        if d > 0.99999 {
            return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        }
        if d < -0.99999 {
            let ref = (abs(a.x) < 0.9) ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 1, 0)
            let ortho = safeNormalize(simd_cross(a, ref), fallback: SIMD3<Float>(0, 0, 1))
            return simd_quatf(angle: .pi, axis: ortho)
        }
        let axis = simd_cross(a, b)
        return simd_normalize(simd_quatf(ix: axis.x, iy: axis.y, iz: axis.z, r: 1.0 + d))
    }
}

import Foundation
import VRMMetalKit
import simd

enum HandSide {
    case left
    case right
    case both
}

/// Unified per-frame skeletal motion output interface.
/// Future VRMA playback and out-of-process Kimodo / ARDY retargeting streams will conform to this protocol.
@MainActor
protocol MotionSource {
    func applyBasePose(to model: VRMModel, restTransforms: [Int: NodeRestTransform])
    func applyProceduralFrame(
        to model: VRMModel,
        restTransforms: [Int: NodeRestTransform],
        elapsed: Float,
        idleBreathingEnabled: Bool
    )
}

struct NodeRestTransform {
    let pos: SIMD3<Float>
    let rot: simd_quatf
    let scale: SIMD3<Float>
}

/// Manages authentic author-authored Unity muscle clips (with procedural fallback for generic VRMs),
/// hand gesture overrides, hair style bone adjustments, and per-frame animation playback.
@MainActor
final class PoseController: MotionSource {
    let animationPlayer = AuthorAnimationPlayer()

    private(set) var poseMode: PetPoseMode = .stand
    private(set) var leftHandGesture: HandGesturePreset = .natural
    private(set) var rightHandGesture: HandGesturePreset = .natural

    private(set) var restNodeTransforms: [Int: NodeRestTransform] = [:]
    private(set) var hairNodeIndices: [String: Int] = [:]
    private var poseStartTime: Float = 0
    private var playAFKIntro: Bool = false

    func captureRestPose(from model: VRMModel) {
        restNodeTransforms.removeAll()
        hairNodeIndices.removeAll()
        for (idx, node) in model.nodes.enumerated() {
            restNodeTransforms[idx] = NodeRestTransform(
                pos: node.translation,
                rot: node.rotation,
                scale: node.scale
            )
            if let name = node.name, name.lowercased().contains("hair") {
                hairNodeIndices[name] = idx
            }
        }
    }

    func loadAuthorAnimations(from folderURL: URL?) {
        animationPlayer.load(from: folderURL)
    }

    func setPoseMode(_ mode: PetPoseMode, at elapsed: Float = 0, playIntro: Bool = true) {
        let wasAFK = (poseMode == .afkBook || poseMode == .afkTea)
        let willAFK = (mode == .afkBook || mode == .afkTea)
        poseMode = mode
        poseStartTime = elapsed
        playAFKIntro = playIntro && willAFK && !wasAFK && (animationPlayer.clip(named: "afk_in") != nil)
    }

    func setHandGesture(_ preset: HandGesturePreset, side: HandSide) {
        switch side {
        case .left: leftHandGesture = preset
        case .right: rightHandGesture = preset
        case .both:
            leftHandGesture = preset
            rightHandGesture = preset
        }
    }

    func applyAll(
        to model: VRMModel,
        recipeStore: AssetRecipeStore,
        profile: ModelProfile,
        hairStyle: HairStyleOption,
        at animTime: Float = 0
    ) {
        applyAuthorOrFallbackPose(to: model, restTransforms: restNodeTransforms, clipTime: animTime)
        applyHandGestureOverrides(to: model, recipeStore: recipeStore)
        applyHairStyle(hairStyle, profile: profile, to: model)
        model.updateNodeTransforms()
    }

    // MARK: - MotionSource

    func applyBasePose(to model: VRMModel, restTransforms: [Int: NodeRestTransform]) {
        applyAuthorOrFallbackPose(to: model, restTransforms: restTransforms, clipTime: 0)
    }

    func applyProceduralFrame(
        to model: VRMModel,
        restTransforms: [Int: NodeRestTransform],
        elapsed t: Float,
        idleBreathingEnabled: Bool
    ) {
        applyProceduralFrame(
            to: model,
            restTransforms: restTransforms,
            recipeStore: nil,
            elapsed: t,
            idleBreathingEnabled: idleBreathingEnabled,
            emotionArousal: 0.0
        )
    }

    func applyProceduralFrame(
        to model: VRMModel,
        restTransforms: [Int: NodeRestTransform],
        recipeStore: AssetRecipeStore?,
        elapsed t: Float,
        idleBreathingEnabled: Bool,
        emotionArousal: Float = 0.0
    ) {
        let localTime = max(0, t - poseStartTime)

        // If entering AFK interactively, play Alice_AFK_In (5s) first then seamlessly transition to Alice_AFK_Loop
        var playedDynamicClip = false
        if playAFKIntro, let introClip = animationPlayer.clip(named: "afk_in") {
            if localTime < introClip.duration {
                applyAuthorClip(introClip, at: localTime, to: model, restTransforms: restTransforms)
                playedDynamicClip = true
            } else {
                playAFKIntro = false
                poseStartTime = t
                if let loopClip = activeAuthorClip() {
                    applyAuthorClip(loopClip, at: 0, to: model, restTransforms: restTransforms)
                    playedDynamicClip = true
                }
            }
        } else if let clip = activeAuthorClip(), clip.duration > 0.05 {
            applyAuthorClip(clip, at: localTime, to: model, restTransforms: restTransforms)
            playedDynamicClip = true
        }

        if !playedDynamicClip {
            // Recompute base static/fallback pose cleanly every frame so layered breathing/LookAt never drift
            applyAuthorOrFallbackPose(to: model, restTransforms: restTransforms, clipTime: 0)
            if let recipeStore {
                applyHandGestureOverrides(to: model, recipeStore: recipeStore)
            }
        }

        guard idleBreathingEnabled, let humanoid = model.humanoid else { return }

        // Organic asymmetric breathing curve: brisk inhale, lingering gentle exhale with micro-pause (~15 breaths/min)
        let tempo = max(0.75, min(1.30, 1.0 + emotionArousal * 0.18))
        let breathPrimary = organicBreathWave(time: t * tempo)
        let breathShoulder = organicBreathWave(time: (t - 0.16) * tempo)
        let breathArm = organicBreathWave(time: (t - 0.28) * tempo)
        let isAFK = (poseMode == .afkBook || poseMode == .afkTea)
        let breathScale: Float = isAFK ? 0.55 : 1.0

        // 1. Ribcage & spine expansion (~2.6° total distributed across spine/chest/upperChest)
        addIdleRotation(bone: .spine, pitch: -breathPrimary * 0.014 * breathScale, humanoid: humanoid, model: model)
        addIdleRotation(bone: .chest, pitch: -breathPrimary * 0.022 * breathScale, humanoid: humanoid, model: model)
        addIdleRotation(bone: .upperChest, pitch: -breathPrimary * 0.012 * breathScale, humanoid: humanoid, model: model)

        // 2. Phase-lagged shoulder micro-rise & gentle openness
        let shoulderRoll = breathShoulder * 0.024 * breathScale
        let shoulderPitch = -breathShoulder * 0.008 * breathScale
        addIdleRotation(bone: .leftShoulder, pitch: shoulderPitch, roll: -shoulderRoll, humanoid: humanoid, model: model)
        addIdleRotation(bone: .rightShoulder, pitch: shoulderPitch, roll: shoulderRoll, humanoid: humanoid, model: model)

        // 3. Soft arm/elbow follow-through so arms never look rigidly welded to the torso
        if !isAFK {
            let armRoll = breathArm * 0.018
            let armPitch = breathArm * 0.010
            addIdleRotation(bone: .leftUpperArm, pitch: armPitch, roll: -armRoll, humanoid: humanoid, model: model)
            addIdleRotation(bone: .rightUpperArm, pitch: armPitch, roll: armRoll, humanoid: humanoid, model: model)
            addIdleRotation(bone: .leftLowerArm, pitch: -breathArm * 0.014, humanoid: humanoid, model: model)
            addIdleRotation(bone: .rightLowerArm, pitch: -breathArm * 0.014, humanoid: humanoid, model: model)
        }

        // 4. Non-repeating subtle weight shift & head float (keeps hair/skirt SpringBone softly alive)
        if !isAFK {
            let swayA = sin(t * 0.41) * 0.65 + sin(t * 0.73 + 1.2) * 0.35
            let swayB = sin(t * 0.29 + 0.7) * 0.6 + sin(t * 0.61 + 2.1) * 0.4

            if poseMode == .stand,
               let hipsIdx = humanoid.getBoneNode(.hips),
               hipsIdx < model.nodes.count {
                model.nodes[hipsIdx].translation.x += swayA * 0.0055
                model.nodes[hipsIdx].translation.y += breathPrimary * 0.0025
                model.nodes[hipsIdx].updateLocalMatrix()
                // Counter-roll spine slightly so upper body stays balanced over shifted hips
                addIdleRotation(bone: .spine, yaw: swayB * 0.014, roll: -swayA * 0.015, humanoid: humanoid, model: model)
            } else {
                addIdleRotation(bone: .spine, yaw: swayB * 0.010, roll: swayA * 0.010, humanoid: humanoid, model: model)
            }

            addIdleRotation(
                bone: .head,
                yaw: swayB * 0.015,
                pitch: breathShoulder * 0.014,
                roll: swayA * 0.020,
                humanoid: humanoid,
                model: model
            )
        }
    }

    /// Asymmetric physiological breath waveform in `[-1, +1]`: smooth brisk inhale, relaxed longer exhale.
    private func organicBreathWave(time: Float) -> Float {
        let phase = (time * 0.26).truncatingRemainder(dividingBy: 1.0)
        let u = phase < 0 ? phase + 1.0 : phase
        // Map [0, 0.38] inhale rise, [0.38, 0.88] long exhale, [0.88, 1.0] soft rest trough
        let raw: Float
        if u < 0.38 {
            let k = u / 0.38
            raw = 0.5 - 0.5 * cos(k * .pi)
        } else if u < 0.88 {
            let k = (u - 0.38) / 0.50
            raw = 0.5 + 0.5 * cos(k * .pi)
        } else {
            raw = 0.0
        }
        return raw * 2.0 - 1.0
    }

    private func addIdleRotation(
        bone: VRMHumanoidBone,
        yaw: Float = 0,
        pitch: Float = 0,
        roll: Float = 0,
        humanoid: VRMHumanoid,
        model: VRMModel
    ) {
        guard let idx = humanoid.getBoneNode(bone), idx < model.nodes.count else { return }
        let q = simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0))
            * simd_quatf(angle: pitch, axis: SIMD3<Float>(1, 0, 0))
            * simd_quatf(angle: roll, axis: SIMD3<Float>(0, 0, 1))
        model.nodes[idx].rotation = simd_normalize(model.nodes[idx].rotation * q)
        model.nodes[idx].updateLocalMatrix()
    }

    func computeBookWorldMatrix(time: Float, profile: ModelProfile) -> simd_float4x4 {
        let bob = (poseMode == .afkBook || poseMode == .afkTea) ? sin(time * 1.4) * 0.015 : 0.0
        let basePos = profile.bookBasePosition
        let pos = SIMD3<Float>(basePos.x, basePos.y + bob, basePos.z)
        let tilt = simd_quatf(angle: profile.bookBaseTilt, axis: SIMD3<Float>(1, 0, 0))
        let yaw = simd_quatf(angle: sin(time * 0.6) * 0.05, axis: SIMD3<Float>(0, 1, 0))
        let rot = float4x4(yaw * tilt)
        var t = matrix_identity_float4x4
        t.columns.3 = SIMD4<Float>(pos.x, pos.y, pos.z, 1.0)
        return t * rot
    }

    // MARK: - Author Clip Playback vs Generic Fallback

    private func activeAuthorClip() -> AuthorAnimationClip? {
        if let exact = animationPlayer.clip(named: poseMode.authorClipID) {
            return exact
        }
        if poseMode == .sit {
            return animationPlayer.clip(named: "sit")
        }
        return nil
    }

    private func applyAuthorOrFallbackPose(to model: VRMModel, restTransforms: [Int: NodeRestTransform], clipTime: Float) {
        if let clip = activeAuthorClip() {
            applyAuthorClip(clip, at: clipTime, to: model, restTransforms: restTransforms)
            return
        }
        applyGenericFallbackPose(to: model, restTransforms: restTransforms)
    }

    private func applyAuthorClip(
        _ clip: AuthorAnimationClip,
        at time: Float,
        to model: VRMModel,
        restTransforms: [Int: NodeRestTransform]
    ) {
        guard let sampled = animationPlayer.sample(clip: clip, at: time) else { return }
        let verticalBias: Float = switch poseMode {
        case .afkBook, .afkTea: 0.14
        case .prone: 0.34
        case .crouch: 0.12
        default: 0.0
        }
        let clipHasOnlyNaturalHands = (leftHandGesture == .natural && rightHandGesture == .natural)
        UnityMuscleRetargeter.apply(
            pose: sampled,
            standReferenceRootT: animationPlayer.standReferenceRootT,
            clipInitialRootZ: animationPlayer.initialRootZ(of: clip),
            verticalBias: verticalBias,
            to: model,
            restTransforms: restTransforms,
            applyFingers: clipHasOnlyNaturalHands
        )
    }

    private func applyGenericFallbackPose(to model: VRMModel, restTransforms: [Int: NodeRestTransform]) {
        let bodyBones: [VRMHumanoidBone] = [
            .hips, .spine, .chest, .upperChest, .neck, .head,
            .leftShoulder, .leftUpperArm, .leftLowerArm, .leftHand,
            .rightShoulder, .rightUpperArm, .rightLowerArm, .rightHand,
            .leftUpperLeg, .leftLowerLeg, .leftFoot, .leftToes,
            .rightUpperLeg, .rightLowerLeg, .rightFoot, .rightToes
        ]
        resetHumanoidBones(bodyBones, on: model, restTransforms: restTransforms)
        rotateBone(.leftUpperArm, on: model, restTransforms: restTransforms, roll: -64)
        rotateBone(.rightUpperArm, on: model, restTransforms: restTransforms, roll: 64)
        rotateBone(.leftLowerArm, on: model, restTransforms: restTransforms, yaw: -14)
        rotateBone(.rightLowerArm, on: model, restTransforms: restTransforms, yaw: 14)

        switch poseMode {
        case .stand:
            break
        case .sit, .afkBook, .afkTea:
            if let hipsIdx = model.humanoid?.getBoneNode(.hips),
               hipsIdx < model.nodes.count,
               let rest = restTransforms[hipsIdx] {
                model.nodes[hipsIdx].translation.y = rest.pos.y * 0.62
                model.nodes[hipsIdx].updateLocalMatrix()
            }
            rotateBone(.leftUpperLeg, on: model, restTransforms: restTransforms, yaw: 5, pitch: -86)
            rotateBone(.rightUpperLeg, on: model, restTransforms: restTransforms, yaw: -5, pitch: -86)
            rotateBone(.leftLowerLeg, on: model, restTransforms: restTransforms, pitch: 86)
            rotateBone(.rightLowerLeg, on: model, restTransforms: restTransforms, pitch: 86)
            rotateBone(.leftUpperArm, on: model, restTransforms: restTransforms, pitch: -14, roll: -56)
            rotateBone(.rightUpperArm, on: model, restTransforms: restTransforms, pitch: -14, roll: 56)
            rotateBone(.leftLowerArm, on: model, restTransforms: restTransforms, yaw: -24, pitch: -28)
            rotateBone(.rightLowerArm, on: model, restTransforms: restTransforms, yaw: 24, pitch: -28)
        case .crouch:
            // Deep grounded squat: hips drop far enough that the feet stay planted on the floor.
            if let hipsIdx = model.humanoid?.getBoneNode(.hips),
               hipsIdx < model.nodes.count,
               let rest = restTransforms[hipsIdx] {
                model.nodes[hipsIdx].translation.y = rest.pos.y * 0.44
                model.nodes[hipsIdx].updateLocalMatrix()
            }
            // Forward lean from the torso, head lifted back up to meet the viewer's eyes.
            rotateBone(.spine, on: model, restTransforms: restTransforms, pitch: 14)
            rotateBone(.chest, on: model, restTransforms: restTransforms, pitch: 10)
            rotateBone(.neck, on: model, restTransforms: restTransforms, pitch: -10)
            rotateBone(.head, on: model, restTransforms: restTransforms, pitch: -12)
            // Knees splayed slightly outward with flat, unpointed feet.
            rotateBone(.leftUpperLeg, on: model, restTransforms: restTransforms, yaw: 8, pitch: -116, roll: 5)
            rotateBone(.rightUpperLeg, on: model, restTransforms: restTransforms, yaw: -8, pitch: -116, roll: -5)
            rotateBone(.leftLowerLeg, on: model, restTransforms: restTransforms, pitch: 126)
            rotateBone(.rightLowerLeg, on: model, restTransforms: restTransforms, pitch: 126)
            rotateBone(.leftFoot, on: model, restTransforms: restTransforms, pitch: -14)
            rotateBone(.rightFoot, on: model, restTransforms: restTransforms, pitch: -14)
            // Arms swing forward (-yaw on left / +yaw on right in VRM T-pose) and rest near her knees.
            rotateBone(.leftUpperArm, on: model, restTransforms: restTransforms, yaw: -38, roll: -58)
            rotateBone(.rightUpperArm, on: model, restTransforms: restTransforms, yaw: 38, roll: 58)
            rotateBone(.leftLowerArm, on: model, restTransforms: restTransforms, yaw: -46, pitch: -16)
            rotateBone(.rightLowerArm, on: model, restTransforms: restTransforms, yaw: 46, pitch: -16)
        case .prone:
            // Lie flat on the floor (Y lowered + slightly back) instead of floating in mid-air.
            if let hipsIdx = model.humanoid?.getBoneNode(.hips),
               hipsIdx < model.nodes.count,
               let rest = restTransforms[hipsIdx] {
                model.nodes[hipsIdx].translation.y = rest.pos.y * 0.22
                model.nodes[hipsIdx].translation.z = rest.pos.z - 0.08
                model.nodes[hipsIdx].updateLocalMatrix()
            }
            // Face down, then arch the upper torso and lift the head to look at the camera.
            rotateBone(.hips, on: model, restTransforms: restTransforms, pitch: 84)
            rotateBone(.spine, on: model, restTransforms: restTransforms, pitch: -22)
            rotateBone(.chest, on: model, restTransforms: restTransforms, pitch: -26)
            rotateBone(.neck, on: model, restTransforms: restTransforms, pitch: -16)
            rotateBone(.head, on: model, restTransforms: restTransforms, pitch: -18)
            // Elbows propped forward & down on the floor in front of her chest (-yaw swings left arm forward).
            rotateBone(.leftUpperArm, on: model, restTransforms: restTransforms, yaw: -66, roll: -50)
            rotateBone(.rightUpperArm, on: model, restTransforms: restTransforms, yaw: 66, roll: 50)
            rotateBone(.leftLowerArm, on: model, restTransforms: restTransforms, yaw: -74, roll: 18)
            rotateBone(.rightLowerArm, on: model, restTransforms: restTransforms, yaw: 74, roll: -18)
            // Relaxed playful leg kick behind her (slightly asymmetric so it reads as alive).
            rotateBone(.leftUpperLeg, on: model, restTransforms: restTransforms, yaw: 6, pitch: 8)
            rotateBone(.rightUpperLeg, on: model, restTransforms: restTransforms, yaw: -6, pitch: 12)
            rotateBone(.leftLowerLeg, on: model, restTransforms: restTransforms, pitch: 66)
            rotateBone(.rightLowerLeg, on: model, restTransforms: restTransforms, pitch: 44)
            rotateBone(.leftFoot, on: model, restTransforms: restTransforms, pitch: 24)
            rotateBone(.rightFoot, on: model, restTransforms: restTransforms, pitch: 20)
        }
    }

    // MARK: - Hand Overrides & Hair

    func applyHandGestureOverrides(
        to model: VRMModel,
        recipeStore: AssetRecipeStore,
        applyRelaxedNatural: Bool = false
    ) {
        let leftFingers: [VRMHumanoidBone] = [
            .leftThumbMetacarpal, .leftThumbProximal, .leftThumbDistal,
            .leftIndexProximal, .leftIndexIntermediate, .leftIndexDistal,
            .leftMiddleProximal, .leftMiddleIntermediate, .leftMiddleDistal,
            .leftRingProximal, .leftRingIntermediate, .leftRingDistal,
            .leftLittleProximal, .leftLittleIntermediate, .leftLittleDistal,
        ]
        if leftHandGesture != .natural || applyRelaxedNatural {
            resetHumanoidBones(leftFingers, on: model, restTransforms: restNodeTransforms)
            let rots = (leftHandGesture != .natural)
                ? recipeStore.fingerRotations(for: leftHandGesture, isLeft: true)
                : AssetRecipeStore.relaxedNaturalFingerRotations(isLeft: true)
            for (bone, q) in rots {
                if let idx = model.humanoid?.getBoneNode(bone), idx < model.nodes.count, let rest = restNodeTransforms[idx] {
                    model.nodes[idx].rotation = rest.rot * q
                    model.nodes[idx].updateLocalMatrix()
                }
            }
        }
        let rightFingers: [VRMHumanoidBone] = [
            .rightThumbMetacarpal, .rightThumbProximal, .rightThumbDistal,
            .rightIndexProximal, .rightIndexIntermediate, .rightIndexDistal,
            .rightMiddleProximal, .rightMiddleIntermediate, .rightMiddleDistal,
            .rightRingProximal, .rightRingIntermediate, .rightRingDistal,
            .rightLittleProximal, .rightLittleIntermediate, .rightLittleDistal,
        ]
        if rightHandGesture != .natural || applyRelaxedNatural {
            resetHumanoidBones(rightFingers, on: model, restTransforms: restNodeTransforms)
            let rots = (rightHandGesture != .natural)
                ? recipeStore.fingerRotations(for: rightHandGesture, isLeft: false)
                : AssetRecipeStore.relaxedNaturalFingerRotations(isLeft: false)
            for (bone, q) in rots {
                if let idx = model.humanoid?.getBoneNode(bone), idx < model.nodes.count, let rest = restNodeTransforms[idx] {
                    model.nodes[idx].rotation = rest.rot * q
                    model.nodes[idx].updateLocalMatrix()
                }
            }
        }
    }

    func applyHairStyle(_ style: HairStyleOption, profile: ModelProfile, to model: VRMModel) {
        for (_, idx) in hairNodeIndices where idx < model.nodes.count {
            if let rest = restNodeTransforms[idx] {
                model.nodes[idx].rotation = rest.rot
                model.nodes[idx].updateLocalMatrix()
            }
        }
        guard let adjustments = profile.hairStyles[style.rawValue] else { return }
        for adj in adjustments {
            if let idx = hairNodeIndices[adj.nodeName], let rest = restNodeTransforms[idx] {
                model.nodes[idx].rotation = simd_quatf(angle: adj.angleRad, axis: adj.normalizedAxis) * rest.rot
                model.nodes[idx].updateLocalMatrix()
            }
        }
    }

    // MARK: - Helpers

    private func resetHumanoidBones(_ bones: [VRMHumanoidBone], on model: VRMModel, restTransforms: [Int: NodeRestTransform]) {
        for bone in bones {
            if let idx = model.humanoid?.getBoneNode(bone), idx < model.nodes.count, let rest = restTransforms[idx] {
                model.nodes[idx].translation = rest.pos
                model.nodes[idx].rotation = rest.rot
                model.nodes[idx].scale = rest.scale
                model.nodes[idx].updateLocalMatrix()
            }
        }
    }

    private func rotateBone(
        _ bone: VRMHumanoidBone,
        on model: VRMModel,
        restTransforms: [Int: NodeRestTransform],
        yaw: Float = 0,
        pitch: Float = 0,
        roll: Float = 0
    ) {
        guard let idx = model.humanoid?.getBoneNode(bone), idx < model.nodes.count, let rest = restTransforms[idx] else { return }
        let q = simd_quatf(angle: yaw * .pi / 180.0, axis: SIMD3<Float>(0, 1, 0))
            * simd_quatf(angle: pitch * .pi / 180.0, axis: SIMD3<Float>(1, 0, 0))
            * simd_quatf(angle: roll * .pi / 180.0, axis: SIMD3<Float>(0, 0, 1))
        model.nodes[idx].rotation = q * rest.rot
        model.nodes[idx].updateLocalMatrix()
    }
}

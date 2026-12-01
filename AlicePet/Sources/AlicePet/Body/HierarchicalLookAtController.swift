import AppKit
import Foundation
import VRMMetalKit
import simd

/// Game-grade hierarchical mouse LookAt controller with contrapposto ("反绑") torso counter-roll,
/// critically damped springs, automatic back-facing dropout, and ARDY/VRMA/VMC arbitration.
///
/// Layering contract:
/// - Runs in **Layer 1 (additive)** right after Layer 0 + `SpeechGestureLayer`.
/// - When `activeBodySource == .authorPose`, drives Eyes + Head (with gentle roll tilt) + Neck +
///   Contrapposto Chest/Spine (subtle opposite lateral roll/lean so the torso counterbalances the head turn).
/// - When `activeBodySource == .ardy` or `.vrma`, smoothly fades Chest/Spine weight to `0.0` so it
///   never fights AI locomotion or authored choreography, while keeping Eyes alive and Head very subtle.
/// - When the camera orbits behind the character or cursor yaw exceeds ~110°, smoothly returns to forward.
@MainActor
final class HierarchicalLookAtController {
    /// Critically damped spring state for 1D angle smoothing (frame-rate independent at 20/30/60 FPS).
    private struct Spring1D {
        var value: Float = 0
        var velocity: Float = 0

        mutating func step(target: Float, smoothTime: Float, dt: Float) -> Float {
            let safeDt = max(1e-4, min(dt, 0.05))
            let omega = 2.0 / max(smoothTime, 0.015)
            let x = omega * safeDt
            let expFactor = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x)
            let change = value - target
            let temp = (velocity + omega * change) * safeDt
            velocity = (velocity - omega * temp) * expFactor
            value = target + (change + temp) * expFactor
            return value
        }

        mutating func reset() {
            value = 0
            velocity = 0
        }
    }

    private var eyeYawSpring = Spring1D()
    private var eyePitchSpring = Spring1D()
    private var headYawSpring = Spring1D()
    private var headPitchSpring = Spring1D()
    private var neckYawSpring = Spring1D()
    private var neckPitchSpring = Spring1D()
    private var bodyYawSpring = Spring1D()
    private var bodyCounterRollSpring = Spring1D()
    private var bodyPitchSpring = Spring1D()
    private var sourceAuthoritySpring = Spring1D()
    private var torsoAuthoritySpring = Spring1D()

    private var lastMouseScreen: NSPoint = .zero
    private var mouseStationaryTime: TimeInterval = 0

    // Autonomous idle gaze wander (true return-to-center + stochastic glances)
    private var idleWanderTargetYaw: Float = 0
    private var idleWanderTargetPitch: Float = 0
    private var idleWanderNextChangeTime: TimeInterval = 0
    private var idleWanderHoldingGlance: Bool = false
    private var lastIdleGlanceSign: Float = 1

    func reset() {
        eyeYawSpring.reset()
        eyePitchSpring.reset()
        headYawSpring.reset()
        headPitchSpring.reset()
        neckYawSpring.reset()
        neckPitchSpring.reset()
        bodyYawSpring.reset()
        bodyCounterRollSpring.reset()
        bodyPitchSpring.reset()
        sourceAuthoritySpring.reset()
        torsoAuthoritySpring.reset()
        mouseStationaryTime = 0
        idleWanderTargetYaw = 0
        idleWanderTargetPitch = 0
        idleWanderNextChangeTime = 0
        idleWanderHoldingGlance = false
        lastIdleGlanceSign = 1
    }

    /// Evaluates hierarchical contrapposto body LookAt (additive on Spine/Chest/Neck/Head)
    /// and updates `VRMRenderer.lookAtController` for fast eye saccades.
    func apply(
        to model: VRMModel,
        renderer: VRMRenderer,
        enabled: Bool,
        poseMode: PetPoseMode,
        activeBodySource: AnimationMixer.BodyLayerSource,
        isEyeAndBlinkCaptured: Bool,
        cameraEyeWorld: SIMD3<Float>,
        cameraTargetWorld: SIMD3<Float>,
        avatarWorldPosition: SIMD3<Float>,
        avatarWorldYaw: Float,
        window: NSWindow?,
        elapsed: Float,
        dt: TimeInterval
    ) {
        let fdt = Float(max(0.001, min(dt, 0.05)))

        // Determine per-source authority so we NEVER fight ARDY / VRMA / VMC bones
        let targetHeadAuth: Float
        let targetTorsoAuth: Float
        if !enabled || isEyeAndBlinkCaptured || poseMode == .afkBook {
            targetHeadAuth = 0.0
            targetTorsoAuth = 0.0
        } else {
            switch activeBodySource {
            case .authorPose:
                targetHeadAuth = 1.0
                targetTorsoAuth = (poseMode == .prone) ? 0.35 : 1.0
            case .ardy, .vrma:
                // Keep subtle glance on head/eyes while completely releasing spine/chest to choreography
                targetHeadAuth = 0.28
                targetTorsoAuth = 0.0
            case .externalVMC:
                targetHeadAuth = 0.0
                targetTorsoAuth = 0.0
            }
        }

        let headAuth = sourceAuthoritySpring.step(target: targetHeadAuth, smoothTime: 0.22, dt: fdt)
        let torsoAuth = torsoAuthoritySpring.step(target: targetTorsoAuth, smoothTime: 0.25, dt: fdt)

        // Compute desired local yaw/pitch from cursor projected into character-local frame
        var desiredYaw: Float = 0
        var desiredPitch: Float = 0
        var frontVisibility: Float = 0

        if enabled, let window, poseMode != .afkBook, !isEyeAndBlinkCaptured {
            // Character world forward (+Z rotated by avatarWorldYaw around Y)
            let charFwd = SIMD3<Float>(sin(avatarWorldYaw), 0, cos(avatarWorldYaw))
            let charRight = SIMD3<Float>(cos(avatarWorldYaw), 0, -sin(avatarWorldYaw))
            let headPosApprox = avatarWorldPosition + SIMD3<Float>(0, 1.25, 0)
            let toCamera = cameraEyeWorld - headPosApprox
            let toCamHoriz = SIMD3<Float>(toCamera.x, 0, toCamera.z)
            let camDistHoriz = simd_length(toCamHoriz)
            let frontDot: Float = (camDistHoriz > 1e-4)
                ? simd_dot(charFwd, toCamHoriz / camDistHoriz)
                : 1.0

            // Smoothly fade out LookAt as camera orbits behind the character (frontDot: 0.25 -> -0.10)
            frontVisibility = smoothstep(edge0: -0.10, edge1: 0.28, x: frontDot)

            if frontVisibility > 0.001 {
                let mouseScreen = NSEvent.mouseLocation
                if abs(mouseScreen.x - lastMouseScreen.x) + abs(mouseScreen.y - lastMouseScreen.y) > 1.5 {
                    lastMouseScreen = mouseScreen
                    mouseStationaryTime = 0
                    idleWanderTargetYaw = 0
                    idleWanderTargetPitch = 0
                    idleWanderHoldingGlance = false
                    idleWanderNextChangeTime = 0
                } else {
                    mouseStationaryTime += dt
                }

                let frame = window.frame
                let centerX = frame.midX
                let eyeY = frame.minY + frame.height * 0.64
                let normX = Float(max(-1.8, min(1.8, (mouseScreen.x - centerX) / max(frame.width * 0.72, 160))))
                let normY = Float(max(-1.4, min(1.4, (mouseScreen.y - eyeY) / max(frame.height * 0.68, 180))))

                // Build a 3D target point in front of the camera plane at character depth
                let camFwd = simd_normalize(cameraTargetWorld - cameraEyeWorld)
                let camRight = simd_normalize(simd_cross(camFwd, SIMD3<Float>(0, 1, 0)))
                let camUp = simd_cross(camRight, camFwd)

                let lookDist = max(simd_length(cameraEyeWorld - headPosApprox), 0.7)
                // Place virtual cursor target slightly closer to camera so gaze converges naturally
                let planeCenter = headPosApprox + toCamera * 0.65
                let worldTarget = planeCenter
                    + camRight * (normX * lookDist * 0.55)
                    + camUp * (normY * lookDist * 0.42)

                let toTarget = worldTarget - headPosApprox
                let localFwd = simd_dot(toTarget, charFwd)
                let localRight = simd_dot(toTarget, charRight)
                let localUp = toTarget.y

                // Character-local yaw (+left / -right matching VRM +Y rotation) & pitch
                let rawYaw = atan2(localRight, max(localFwd, 0.05))
                let horizDist = max(hypot(localRight, max(localFwd, 0.05)), 0.05)
                let rawPitch = atan2(localUp, horizDist)

                // Soft cone attenuation: full up to 65°, smooth fade 65°..110°, zero behind
                let absYawDeg = abs(rawYaw) * 180.0 / .pi
                let coneWeight = 1.0 - smoothstep(edge0: 65.0, edge1: 110.0, x: absYawDeg)

                // Abandoned cursor: after ~4s the cursor weight relaxes smoothly ALL the way to 0 so
                // gaze returns to forward, then a stochastic idle-wander loop takes over.
                let idleProgress = smoothstep(edge0: 4.0, edge1: 5.8, x: Float(mouseStationaryTime))
                let mouseFollowWeight = 1.0 - idleProgress

                if mouseStationaryTime > 4.0 {
                    if idleWanderNextChangeTime <= 0 {
                        idleWanderNextChangeTime = mouseStationaryTime + Double.random(in: 2.2...4.5)
                    }
                    if mouseStationaryTime >= idleWanderNextChangeTime {
                        if idleWanderHoldingGlance {
                            // Gently settle back near center before the next glance
                            idleWanderTargetYaw = Float.random(in: -0.05...0.05)
                            idleWanderTargetPitch = Float.random(in: -0.04...0.04)
                            idleWanderHoldingGlance = false
                            idleWanderNextChangeTime = mouseStationaryTime + Double.random(in: 3.2...6.8)
                        } else {
                            // Subtle natural glance, biased to alternate sides like real saccades
                            if Float.random(in: 0...1) < 0.7 { lastIdleGlanceSign = -lastIdleGlanceSign }
                            idleWanderTargetYaw = lastIdleGlanceSign * Float.random(in: 0.14...0.34)
                            idleWanderTargetPitch = Float.random(in: -0.10...0.14)
                            idleWanderHoldingGlance = true
                            idleWanderNextChangeTime = mouseStationaryTime + Double.random(in: 1.1...2.2)
                        }
                    }
                }

                let cursorYaw = clamp(rawYaw, -0.95, 0.95) * coneWeight * mouseFollowWeight
                let cursorPitch = clamp(rawPitch, -0.58, 0.55) * coneWeight * mouseFollowWeight
                let gentleDriftYaw = sin(elapsed * 0.37) * 0.025 * idleProgress
                let gentleDriftPitch = cos(elapsed * 0.29) * 0.015 * idleProgress
                desiredYaw = (cursorYaw + (idleWanderTargetYaw + gentleDriftYaw) * idleProgress) * frontVisibility
                desiredPitch = (cursorPitch + (idleWanderTargetPitch + gentleDriftPitch) * idleProgress) * frontVisibility
            }
        }

        // Step critically damped springs with biological lead-lag hierarchy:
        // Eyes (fastest) -> Head -> Neck -> Contrapposto Chest/Spine (slowest, counter-rolling!)
        let eyeYaw = eyeYawSpring.step(target: desiredYaw, smoothTime: 0.055, dt: fdt)
        let eyePitch = eyePitchSpring.step(target: desiredPitch, smoothTime: 0.055, dt: fdt)

        let headTargetYaw = clamp(desiredYaw * 0.52, -0.50, 0.50) * headAuth
        let headTargetPitch = clamp(-desiredPitch * 0.52, -0.30, 0.32) * headAuth
        let headYaw = headYawSpring.step(target: headTargetYaw, smoothTime: 0.16, dt: fdt)
        let headPitch = headPitchSpring.step(target: headTargetPitch, smoothTime: 0.16, dt: fdt)

        let neckTargetYaw = clamp(desiredYaw * 0.24, -0.24, 0.24) * headAuth
        let neckTargetPitch = clamp(-desiredPitch * 0.24, -0.15, 0.16) * headAuth
        let neckYaw = neckYawSpring.step(target: neckTargetYaw, smoothTime: 0.20, dt: fdt)
        let neckPitch = neckPitchSpring.step(target: neckTargetPitch, smoothTime: 0.20, dt: fdt)

        // Contrapposto ("反绑") torso counterbalance:
        // When head turns toward one side (e.g. left, +yaw), the upper torso subtly counter-twists
        // and leans/rolls slightly toward the OPPOSITE side, forming a natural anime S-curve!
        let bodyTargetYaw = clamp(-desiredYaw * 0.14, -0.14, 0.14) * torsoAuth
        let bodyTargetCounterRoll = clamp(desiredYaw * 0.12, -0.11, 0.11) * torsoAuth
        let bodyTargetPitch = clamp(-desiredPitch * 0.12, -0.09, 0.09) * torsoAuth
        let bodyYaw = bodyYawSpring.step(target: bodyTargetYaw, smoothTime: 0.34, dt: fdt)
        let bodyCounterRoll = bodyCounterRollSpring.step(target: bodyTargetCounterRoll, smoothTime: 0.34, dt: fdt)
        let bodyPitch = bodyPitchSpring.step(target: bodyTargetPitch, smoothTime: 0.34, dt: fdt)

        // Apply additive skeletal rotations onto Humanoid bones
        if let humanoid = model.humanoid {
            if abs(bodyYaw) + abs(bodyCounterRoll) + abs(bodyPitch) > 1e-4 {
                // Spine takes gentle lower counter-lean; Chest carries the opposite contrapposto twist
                applyAdditive(
                    bone: .spine,
                    yaw: bodyYaw * 0.45,
                    pitch: bodyPitch * 0.45,
                    roll: bodyCounterRoll * 0.55,
                    humanoid: humanoid,
                    model: model
                )
                let upperTorsoBone: VRMHumanoidBone = (humanoid.getBoneNode(.upperChest) != nil) ? .upperChest : .chest
                applyAdditive(
                    bone: .chest,
                    yaw: bodyYaw * 0.55,
                    pitch: bodyPitch * 0.55,
                    roll: bodyCounterRoll * 0.45,
                    humanoid: humanoid,
                    model: model
                )
                if upperTorsoBone == .upperChest {
                    applyAdditive(
                        bone: .upperChest,
                        yaw: -bodyYaw * 0.25,
                        pitch: 0,
                        roll: -bodyCounterRoll * 0.20,
                        humanoid: humanoid,
                        model: model
                    )
                }
            }

            if abs(neckYaw) + abs(neckPitch) > 1e-4 {
                applyAdditive(
                    bone: .neck,
                    yaw: neckYaw,
                    pitch: neckPitch,
                    roll: -neckYaw * 0.08,
                    humanoid: humanoid,
                    model: model
                )
            }

            if abs(headYaw) + abs(headPitch) > 1e-4 {
                // Cute subtle head tilt opposite to yaw for expressive anime appeal
                let cuteHeadRoll = -headYaw * 0.14
                applyAdditive(
                    bone: .head,
                    yaw: headYaw,
                    pitch: headPitch,
                    roll: cuteHeadRoll,
                    humanoid: humanoid,
                    model: model
                )
            }
        }

        // Update VRMMetalKit eye lookAt with residual gaze angle (what Head+Neck didn't already cover)
        if let lookAt = renderer.lookAtController, !isEyeAndBlinkCaptured {
            if poseMode == .afkBook {
                lookAt.target = .headLocalPoint(SIMD3<Float>(0, -0.35, 1.0))
            } else if enabled {
                let residualYaw = clamp(eyeYaw - (headYaw + neckYaw) * 0.72, -0.55, 0.55)
                let residualPitch = clamp(eyePitch + (headPitch + neckPitch) * 0.72, -0.40, 0.40)
                let gx = sin(residualYaw) * 1.15
                let gy = sin(residualPitch) * 0.95
                let gz = max(0.35, cos(residualYaw) * cos(residualPitch))
                lookAt.target = .headLocalPoint(SIMD3<Float>(gx, gy, gz))
            } else {
                lookAt.target = .forward
            }
        }
    }

    private func applyAdditive(
        bone: VRMHumanoidBone,
        yaw: Float,
        pitch: Float,
        roll: Float,
        humanoid: VRMHumanoid,
        model: VRMModel
    ) {
        guard let idx = humanoid.getBoneNode(bone), idx < model.nodes.count else { return }
        let qYaw = simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0))
        let qPitch = simd_quatf(angle: pitch, axis: SIMD3<Float>(1, 0, 0))
        let qRoll = simd_quatf(angle: roll, axis: SIMD3<Float>(0, 0, 1))
        let delta = qYaw * qPitch * qRoll
        model.nodes[idx].rotation = simd_normalize(model.nodes[idx].rotation * delta)
        model.nodes[idx].updateLocalMatrix()
    }

    private func smoothstep(edge0: Float, edge1: Float, x: Float) -> Float {
        let t = clamp((x - edge0) / max(edge1 - edge0, 1e-5), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    }

    private func clamp(_ v: Float, _ lo: Float, _ hi: Float) -> Float {
        min(max(v, lo), hi)
    }
}

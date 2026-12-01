import Foundation
import simd

/// Orchestrates multi-step autonomous Picture-World behavior chains (e.g. walk with ARDY to a sofa,
/// align & turn outward, sit down smoothly via SLERP crossfade, and hold seated Idle until the next
/// user or LLM command). Also walks her gently home to the scene spawn when the user double-clicks
/// reset, instead of teleporting.
@MainActor
final class SceneActionController {
    enum Phase: Equatable {
        case idle
        case walkingToAnchor(SceneAnchor)
        case aligningToAnchor(anchor: SceneAnchor, elapsed: TimeInterval, duration: TimeInterval, startPos: SIMD3<Float>, startYaw: Float)
        case seatedIdle(SceneAnchor)
        case walkingHome(targetPos: SIMD3<Float>, targetYaw: Float)
        case aligningHome(elapsed: TimeInterval, duration: TimeInterval, startPos: SIMD3<Float>, startYaw: Float, targetPos: SIMD3<Float>, targetYaw: Float)
    }

    private(set) var phase: Phase = .idle
    private var walkElapsed: TimeInterval = 0
    private var lastWalkPosXZ: SIMD2<Float>?
    private var stallElapsed: TimeInterval = 0

    var onPhaseChanged: (() -> Void)?

    var activeTaskIdentifier: String? {
        switch phase {
        case .idle: return nil
        case .walkingToAnchor(let a): return "walking_to:\(a.id)"
        case .aligningToAnchor(let a, _, _, _, _): return "aligning_to:\(a.id)"
        case .seatedIdle(let a): return "seated_idle:\(a.id)"
        case .walkingHome: return "walking_home"
        case .aligningHome: return "aligning_home"
        }
    }

    var seatedAnchor: SceneAnchor? {
        if case .seatedIdle(let a) = phase { return a }
        return nil
    }

    /// True while actively walking along an A* path or smoothly aligning onto a seat anchor.
    var isActivelyMoving: Bool {
        switch phase {
        case .walkingToAnchor, .aligningToAnchor, .walkingHome, .aligningHome: return true
        case .idle, .seatedIdle: return false
        }
    }

    /// True while the double-click "walk back home & face camera" chain is running.
    var isReturningHome: Bool {
        switch phase {
        case .walkingHome, .aligningHome: return true
        case .idle, .walkingToAnchor, .aligningToAnchor, .seatedIdle: return false
        }
    }

    /// Remaining waypoints of the A* route to the current target (empty = walk straight at it).
    private var walkPath: [SIMD2<Float>] = []

    var activeWalkGoalXZ: SIMD2<Float>? {
        switch phase {
        case .walkingToAnchor(let a):
            return walkPath.first ?? SIMD2<Float>(a.approachPos.x, a.approachPos.z)
        case .walkingHome(let targetPos, _):
            return walkPath.first ?? SIMD2<Float>(targetPos.x, targetPos.z)
        case .idle, .aligningToAnchor, .seatedIdle, .aligningHome:
            return nil
        }
    }

    /// Starts the autonomous chain: ARDY walks to `anchor.approachPosition` -> aligns onto seat ->
    /// sits down and holds seated Idle until the next command.
    @discardableResult
    func startWalkAndSit(anchor: SceneAnchor, on controller: PetController) -> Bool {
        guard controller.isPictureWorldActive else { return false }

        // If already seated at another spot, stand up onto its approach floor first
        if case .seatedIdle(let prev) = phase {
            if prev.id == anchor.id { return true }
            controller.pictureWorldRenderer.avatarWorldPosition = prev.approachPos
            controller.setPoseMode(.stand)
        }

        walkElapsed = 0
        stallElapsed = 0
        let startPos = controller.pictureWorldRenderer.avatarWorldPosition
        let startXZ = SIMD2<Float>(startPos.x, startPos.z)
        lastWalkPosXZ = startXZ

        // Route around furniture instead of walking through it. Falls back to a straight
        // line when the scene has no walkable grid (hand-authored scenes).
        let goalXZ = SIMD2<Float>(anchor.approachPos.x, anchor.approachPos.z)
        if let grid = controller.pictureWorldRenderer.roomGrid,
           let path = grid.findPath(from: startXZ, to: goalXZ) {
            walkPath = path
            AppLogger.shared.info("SceneAction", "A* route to '\(anchor.label)': \(path.count) leg(s) \(Self.describe(path))")
        } else {
            walkPath = []
        }

        // Start or redirect ARDY with a gentle forward-walking prompt
        let walkPrompt = "a petite gentle young girl walks slowly and gracefully forward with small light steps"
        controller.localArdyService.currentPrompt = walkPrompt
        if controller.localArdyActive {
            controller.localArdyService.sendLivePrompt(walkPrompt)
        } else {
            guard controller.startArdyMotionTest() else { return false }
        }

        phase = .walkingToAnchor(anchor)
        AppLogger.shared.info("SceneAction", "Started walk-and-sit chain -> '\(anchor.label)' (id=\(anchor.id), approach=\(anchor.approachPos), seat=\(anchor.targetPos))")
        onPhaseChanged?()
        return true
    }

    /// Walks ARDY gently back to the scene spawn and turns her to face the camera, so a
    /// double-click reset never hard-teleports her while generative motion is live.
    @discardableResult
    func startWalkHome(on controller: PetController) -> Bool {
        guard controller.isPictureWorldActive && controller.localArdyActive else { return false }

        let targetPos = controller.pictureWorldRenderer.config?.spawnPos ?? .zero
        let targetYaw = controller.pictureWorldRenderer.config?.avatarSpawnYawRad ?? 0.0

        // Stand up onto the floor in front of the seat before walking home.
        if case .seatedIdle(let prev) = phase {
            controller.pictureWorldRenderer.avatarWorldPosition = prev.approachPos
            controller.setPoseMode(.stand)
        }

        // Kill any lingering One-Shot lease before the walk starts: otherwise it would expire
        // mid-walk and hand ARDY back to its old wandering posture prompt.
        controller.ardyLeaseController.reset()

        walkElapsed = 0
        stallElapsed = 0
        let curPos = controller.pictureWorldRenderer.avatarWorldPosition
        let curYaw = controller.pictureWorldRenderer.avatarWorldYaw
        let startXZ = SIMD2<Float>(curPos.x, curPos.z)
        let goalXZ = SIMD2<Float>(targetPos.x, targetPos.z)
        lastWalkPosXZ = startXZ

        let dist = hypot(curPos.x - targetPos.x, curPos.z - targetPos.z)
        let yawDelta = abs(Self.shortestAngleDelta(from: curYaw, to: targetYaw))
        let deltaText = "dist=\(String(format: "%.2fm", dist)), yawΔ=\(String(format: "%.0f°", yawDelta * 180 / .pi))"

        // Already standing on the spawn: only turn smoothly to face the camera.
        if dist <= 0.16 {
            phase = .aligningHome(
                elapsed: 0, duration: 0.55,
                startPos: curPos, startYaw: curYaw,
                targetPos: targetPos, targetYaw: targetYaw
            )
            AppLogger.shared.info("SceneAction", "Already near origin (\(deltaText)) -> aligning to face the camera")
            onPhaseChanged?()
            return true
        }

        // Route around furniture with A*, or fall back to a straight line without a grid.
        if let grid = controller.pictureWorldRenderer.roomGrid,
           let path = grid.findPath(from: startXZ, to: goalXZ) {
            walkPath = path
            AppLogger.shared.info("SceneAction", "A* route home: \(path.count) leg(s) \(Self.describe(path))")
        } else {
            walkPath = []
        }

        let walkPrompt = "a petite gentle young girl walks slowly and gracefully forward with small light steps"
        controller.localArdyService.sendLivePrompt(walkPrompt)

        phase = .walkingHome(targetPos: targetPos, targetYaw: targetYaw)
        AppLogger.shared.info("SceneAction", "Walking home to origin (\(deltaText)) -> will align & face the camera")
        onPhaseChanged?()
        return true
    }

    /// Exits seated Idle (standing up cleanly onto the floor in front of the seat) or cancels active walk.
    func standUpOrCancel(on controller: PetController, stopArdy: Bool = false) {
        switch phase {
        case .idle:
            return
        case .seatedIdle(let anchor):
            controller.pictureWorldRenderer.avatarWorldPosition = anchor.approachPos
            controller.setPoseMode(.stand)
            AppLogger.shared.info("SceneAction", "Stood up from '\(anchor.label)' -> floor \(anchor.approachPos)")
        case .walkingToAnchor(let anchor), .aligningToAnchor(let anchor, _, _, _, _):
            if stopArdy {
                controller.stopArdyMotionTest()
            }
            AppLogger.shared.info("SceneAction", "Cancelled walk-and-sit toward '\(anchor.label)'")
        case .walkingHome, .aligningHome:
            if stopArdy {
                controller.stopArdyMotionTest()
            }
            AppLogger.shared.info("SceneAction", "Cancelled walk home toward origin")
        }
        phase = .idle
        walkElapsed = 0
        stallElapsed = 0
        lastWalkPosXZ = nil
        walkPath.removeAll()
        onPhaseChanged?()
    }

    func reset() {
        phase = .idle
        walkElapsed = 0
        stallElapsed = 0
        lastWalkPosXZ = nil
        walkPath.removeAll()
    }

    /// Evaluates one frame of the active behavior chain inside `PetController.draw(in:)`.
    func tick(dt: TimeInterval, on controller: PetController, viewportAspect: Float) {
        guard controller.isPictureWorldActive else {
            if phase != .idle {
                reset()
                onPhaseChanged?()
            }
            return
        }

        let clampedDt = min(max(dt, 0.0), 0.1)

        switch phase {
        case .idle, .seatedIdle:
            return

        case .walkingToAnchor(let anchor):
            walkElapsed += clampedDt
            let curPos = controller.pictureWorldRenderer.avatarWorldPosition
            let curXZ = SIMD2<Float>(curPos.x, curPos.z)
            let finalGoalXZ = SIMD2<Float>(anchor.approachPos.x, anchor.approachPos.z)
            // Advance along the A* route: a waypoint counts as reached once she is on top of it.
            while let next = walkPath.first, simd_length(next - curXZ) <= 0.20 {
                walkPath.removeFirst()
            }
            let goalXZ = walkPath.first ?? finalGoalXZ
            let dist = simd_length(goalXZ - curXZ)

            // Fallback gentle locomotion assist only if ARDY takes >1.5s to start moving forward
            if let last = lastWalkPosXZ {
                let moved = simd_length(curXZ - last)
                if moved < 0.0005 {
                    stallElapsed += clampedDt
                } else {
                    stallElapsed = 0
                }
            }
            lastWalkPosXZ = curXZ

            if stallElapsed > 1.8 && controller.animationMixer.activeBodySource == .ardy && dist > 0.16 {
                // Keep natural slow girl walking pace (~0.48 m/s) along ARDY's stepping gait if ARDY cycles in place
                let dir = (goalXZ - curXZ) / max(dist, 1e-4)
                let step = min(dist, Float(clampedDt) * 0.48)
                controller.pictureWorldRenderer.avatarWorldPosition = SIMD3<Float>(curXZ.x + dir.x * step, 0.0, curXZ.y + dir.y * step)
                let desiredYaw = atan2(dir.x, dir.y)
                controller.pictureWorldRenderer.avatarWorldYaw = Self.slerpAngle(
                    controller.pictureWorldRenderer.avatarWorldYaw,
                    desiredYaw,
                    t: Float(min(1.0, clampedDt * 5.0))
                )
            }

            let updatedPos = controller.pictureWorldRenderer.avatarWorldPosition
            let updatedDist = simd_length(finalGoalXZ - SIMD2<Float>(updatedPos.x, updatedPos.z))
            if (walkPath.isEmpty && updatedDist <= 0.18) || walkElapsed > 20.0 {
                // Arrived right in front of the sofa -> transition to aligning & turning outward to sit
                phase = .aligningToAnchor(
                    anchor: anchor,
                    elapsed: 0,
                    duration: 0.70,
                    startPos: updatedPos,
                    startYaw: controller.pictureWorldRenderer.avatarWorldYaw
                )
                AppLogger.shared.info("SceneAction", "Reached '\(anchor.label)' approach (dist=\(String(format: "%.2fm", updatedDist))) -> aligning & sitting down")
                onPhaseChanged?()
            }

        case .aligningToAnchor(let anchor, let elapsed, let duration, let startPos, let startYaw):
            let nextElapsed = elapsed + clampedDt
            let rawT = Float(min(nextElapsed / max(duration, 0.05), 1.0))
            let smoothT = rawT * rawT * (3.0 - 2.0 * rawT)

            // Seated Y elevation, so Alice's thighs rest on the measured cushion. Measured
            // against the local floor rather than world Y=0, because the floor surface is
            // fitted (and slightly curved) — the root transform adds that back.
            let seatYOffset: Float = {
                guard let seatH = anchor.seatHeight else { return 0.0 }
                let localGround = controller.pictureWorldRenderer.groundHeight(
                    atX: anchor.targetPos.x, z: anchor.targetPos.z)
                // Author `sit` pose places the seated thigh underside ~0.42 m above the root.
                return min(max(seatH - localGround - 0.42, -0.15), 0.25)
            }()
            let finalSeatPos = SIMD3<Float>(anchor.targetPos.x, seatYOffset, anchor.targetPos.z)
            controller.pictureWorldRenderer.avatarWorldPosition = simd_mix(startPos, finalSeatPos, SIMD3<Float>(repeating: smoothT))
            controller.pictureWorldRenderer.avatarWorldYaw = Self.slerpAngle(startYaw, anchor.facingYawRad, t: smoothT)

            if rawT >= 0.55 && controller.poseMode != .sit {
                // Switch base Layer 0 to `.sit` and stop ARDY so AnimationMixer's 0.35s SLERP smoothly sits Alice down!
                controller.setPoseMode(.sit)
                controller.stopArdyMotionTest()
            }

            if rawT >= 1.0 {
                controller.pictureWorldRenderer.avatarWorldPosition = finalSeatPos
                controller.pictureWorldRenderer.avatarWorldYaw = anchor.facingYawRad
                if controller.poseMode != .sit {
                    controller.setPoseMode(.sit)
                }
                if controller.localArdyActive {
                    controller.stopArdyMotionTest()
                }
                phase = .seatedIdle(anchor)
                controller.applySeatedUprightPostureIfNeeded()
                controller.applyPictureWorldRootTransform()
                controller.settleSpringBonePhysics(warmupSteps: 30)
                AppLogger.shared.info("SceneAction", "Seated Idle at '\(anchor.label)' (pos=\(finalSeatPos), yaw=\(String(format: "%.1f°", anchor.facingYawRad * 180 / .pi))) — holding until next command")
                onPhaseChanged?()
            } else {
                phase = .aligningToAnchor(
                    anchor: anchor,
                    elapsed: nextElapsed,
                    duration: duration,
                    startPos: startPos,
                    startYaw: startYaw
                )
            }

        case .walkingHome(let targetPos, let targetYaw):
            walkElapsed += clampedDt
            let curPos = controller.pictureWorldRenderer.avatarWorldPosition
            let curXZ = SIMD2<Float>(curPos.x, curPos.z)
            let finalGoalXZ = SIMD2<Float>(targetPos.x, targetPos.z)
            // Same A* waypoint stepping as the sofa chain.
            while let next = walkPath.first, simd_length(next - curXZ) <= 0.20 {
                walkPath.removeFirst()
            }
            let goalXZ = walkPath.first ?? finalGoalXZ
            let dist = simd_length(goalXZ - curXZ)

            // Gentle anti-stall locomotion assist if ARDY cycles in place.
            if let last = lastWalkPosXZ {
                stallElapsed = simd_length(curXZ - last) < 0.0005 ? stallElapsed + clampedDt : 0
            }
            lastWalkPosXZ = curXZ

            if stallElapsed > 1.8 && controller.animationMixer.activeBodySource == .ardy && dist > 0.16 {
                let dir = (goalXZ - curXZ) / max(dist, 1e-4)
                let step = min(dist, Float(clampedDt) * 0.50)
                controller.pictureWorldRenderer.avatarWorldPosition = SIMD3<Float>(curXZ.x + dir.x * step, 0.0, curXZ.y + dir.y * step)
                controller.pictureWorldRenderer.avatarWorldYaw = Self.slerpAngle(
                    controller.pictureWorldRenderer.avatarWorldYaw,
                    atan2(dir.x, dir.y),
                    t: Float(min(1.0, clampedDt * 5.0))
                )
            }

            let updatedPos = controller.pictureWorldRenderer.avatarWorldPosition
            let updatedDist = simd_length(finalGoalXZ - SIMD2<Float>(updatedPos.x, updatedPos.z))
            if (walkPath.isEmpty && updatedDist <= 0.16) || walkElapsed > 18.0 {
                phase = .aligningHome(
                    elapsed: 0, duration: 0.65,
                    startPos: updatedPos, startYaw: controller.pictureWorldRenderer.avatarWorldYaw,
                    targetPos: targetPos, targetYaw: targetYaw
                )
                AppLogger.shared.info("SceneAction", "Reached origin (dist=\(String(format: "%.2fm", updatedDist))) -> aligning & turning to face the camera")
                onPhaseChanged?()
            }

        case .aligningHome(let elapsed, let duration, let startPos, let startYaw, let targetPos, let targetYaw):
            let nextElapsed = elapsed + clampedDt
            let rawT = Float(min(nextElapsed / max(duration, 0.05), 1.0))
            let smoothT = rawT * rawT * (3.0 - 2.0 * rawT)

            // Smoothly center her on the spawn and turn to face the camera.
            controller.pictureWorldRenderer.avatarWorldPosition = simd_mix(startPos, targetPos, SIMD3<Float>(repeating: smoothT))
            controller.pictureWorldRenderer.avatarWorldYaw = Self.slerpAngle(startYaw, targetYaw, t: smoothT)

            if rawT >= 1.0 {
                controller.pictureWorldRenderer.avatarWorldPosition = targetPos
                controller.pictureWorldRenderer.avatarWorldYaw = targetYaw
                // Close the triggered-action lease: settle ARDY into its canonical stationary,
                // forward-facing Idle so no stale walking/dancing prompt can resume and she never
                // drifts away from the spawn again.
                let idlePrompt = controller.ardyLeaseController.settleToStationaryIdle()
                controller.pictureWorldRenderer.resetARDYRootTracking()
                controller.localArdyService.sendLivePrompt(idlePrompt)
                phase = .idle
                AppLogger.shared.info("SceneAction", "Returned home & aligned facing camera -> settled into stationary ARDY Idle (pos=\(targetPos), yaw=\(String(format: "%.1f°", targetYaw * 180 / .pi)))")
                onPhaseChanged?()
            } else {
                phase = .aligningHome(
                    elapsed: nextElapsed, duration: duration,
                    startPos: startPos, startYaw: startYaw,
                    targetPos: targetPos, targetYaw: targetYaw
                )
            }
        }
    }

    /// Shortest signed angular difference `to - from`, normalized into `[-π, π]`.
    static func shortestAngleDelta(from: Float, to: Float) -> Float {
        var diff = to - from
        while diff > .pi { diff -= 2 * .pi }
        while diff < -.pi { diff += 2 * .pi }
        return diff
    }

    private static func slerpAngle(_ from: Float, _ to: Float, t: Float) -> Float {
        var res = from + shortestAngleDelta(from: from, to: to) * t
        while res > .pi { res -= 2 * .pi }
        while res < -.pi { res += 2 * .pi }
        return res
    }

    private static func describe(_ path: [SIMD2<Float>]) -> String {
        path.map { "(\(String(format: "%.2f", $0.x)),\(String(format: "%.2f", $0.y)))" }
            .joined(separator: " -> ")
    }
}

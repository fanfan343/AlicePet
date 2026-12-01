import Foundation
import VRMMetalKit
import simd

/// Semantic bone anchor on any standard VRM 0.0/1.0 avatar, used by V1 bone-locked VFX
/// (e.g., hand gift orb, sparkle trail, feet ripple) and C8 soft Camera Focus guidance.
enum BodyBoneAnchor: String, CaseIterable {
    case world = "world"
    case head = "head"
    case chest = "chest"
    case leftHand = "leftHand"
    case rightHand = "rightHand"
    case feet = "feet"

    var displayTitle: String {
        switch self {
        case .world: return "空间原点"
        case .head: return "头部/脸部"
        case .chest: return "胸口"
        case .leftHand: return "左手"
        case .rightHand: return "右手"
        case .feet: return "脚底"
        }
    }

    /// Resolves the live world-space anchor coordinate for any loaded VRM model.
    @MainActor
    func resolveWorldPosition(
        model: VRMModel?,
        fallbackRoot: SIMD3<Float>
    ) -> SIMD3<Float> {
        guard self != .world, let model, let humanoid = model.humanoid else {
            return fallbackRoot
        }

        func bonePos(_ bone: VRMHumanoidBone) -> SIMD3<Float>? {
            guard let idx = humanoid.getBoneNode(bone), idx < model.nodes.count else { return nil }
            let col = model.nodes[idx].worldMatrix.columns.3
            return SIMD3<Float>(col.x, col.y, col.z)
        }

        switch self {
        case .world:
            return fallbackRoot
        case .head:
            if let p = bonePos(.head) { return p + SIMD3<Float>(0, 0.06, 0.02) }
            return fallbackRoot + SIMD3<Float>(0, 1.32, 0)
        case .chest:
            if let p = bonePos(.chest) ?? bonePos(.spine) { return p + SIMD3<Float>(0, 0.04, 0.04) }
            return fallbackRoot + SIMD3<Float>(0, 1.05, 0)
        case .leftHand:
            // Slight forward/up palm offset so a held gift/orb floats gently above the palm
            if let p = bonePos(.leftHand) { return p + SIMD3<Float>(0, 0.05, 0.04) }
            return fallbackRoot + SIMD3<Float>(-0.28, 0.95, 0.14)
        case .rightHand:
            if let p = bonePos(.rightHand) { return p + SIMD3<Float>(0, 0.05, 0.04) }
            return fallbackRoot + SIMD3<Float>(0.28, 0.95, 0.14)
        case .feet:
            if let l = bonePos(.leftFoot), let r = bonePos(.rightFoot) {
                return SIMD3<Float>((l.x + r.x) * 0.5, min(l.y, r.y) - 0.04, (l.z + r.z) * 0.5)
            }
            return fallbackRoot
        }
    }
}

/// Lifecycle controller for ARDY generative motion:
/// - `setPosture` registers a Sustained baseline prompt (`ttl == nil`)
/// - `performAction` runs a finite One-Shot lease (`ttl > 0`) and automatically transitions ARDY
///   back into its own autoregressive Idle (`basePosturePrompt`) when the lease expires, avoiding
///   infinite spin/wave loops while preserving smooth 40-frame momentum continuity.
@MainActor
final class ArdyMotionLeaseController {
    static let defaultIdlePosture = "stands gracefully relaxed with gentle subtle breathing and soft natural sway"

    /// Canonical "she is home" ARDY Idle: planted in place, facing forward (the camera), no drift.
    static let stationaryIdlePrompt = "a petite gentle young girl stands calmly in place facing forward, gently breathing with relaxed arms"

    private(set) var basePosturePrompt: String = ArdyMotionLeaseController.defaultIdlePosture
    private(set) var activeActionPrompt: String?
    private(set) var remainingActionSeconds: TimeInterval = 0
    private(set) var activeEpoch: UInt64 = 0

    var isActionLeaseActive: Bool {
        activeActionPrompt != nil && remainingActionSeconds > 0
    }

    func setPosture(_ prompt: String, epoch: UInt64 = 0) -> String {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            basePosturePrompt = trimmed
        }
        activeActionPrompt = nil
        remainingActionSeconds = 0
        activeEpoch = epoch
        return basePosturePrompt
    }

    func performAction(_ prompt: String, duration: TimeInterval, epoch: UInt64 = 0) -> String {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolved = trimmed.isEmpty ? basePosturePrompt : trimmed
        activeActionPrompt = resolved
        remainingActionSeconds = max(1.0, min(duration, 20.0))
        activeEpoch = epoch
        return resolved
    }

    func reset() {
        activeActionPrompt = nil
        remainingActionSeconds = 0
    }

    /// Terminates any lingering One-Shot lease and re-bases ARDY's Sustained posture on the
    /// canonical stationary, forward-facing Idle. Used when a triggered action (e.g. walk home)
    /// completes, so a stale walk/dance prompt can never resume or make her wander off again.
    @discardableResult
    func settleToStationaryIdle(epoch: UInt64 = 0) -> String {
        basePosturePrompt = Self.stationaryIdlePrompt
        activeActionPrompt = nil
        remainingActionSeconds = 0
        activeEpoch = epoch
        return Self.stationaryIdlePrompt
    }

    /// Advances the One-Shot lease timer. Returns the `basePosturePrompt` on the exact frame
    /// the One-Shot lease expires so caller can smoothly transition ARDY back to ARDY Idle.
    func tick(dt: TimeInterval) -> String? {
        guard activeActionPrompt != nil else { return nil }
        remainingActionSeconds -= max(0.0, min(dt, 0.2))
        if remainingActionSeconds <= 0 {
            activeActionPrompt = nil
            remainingActionSeconds = 0
            return basePosturePrompt
        }
        return nil
    }
}

/// C8 Soft Camera Framing Lease: allows the companion / LLM to gently guide the camera closer to
/// her face (leaning in to speak) or toward a held VFX gift in her hand (`rightHand` / `leftHand`).
/// Strictly P2 soft guidance — yields immediately the instant the user manually drags or scrolls.
@MainActor
final class CameraFocusController {
    struct Lease {
        var anchor: BodyBoneAnchor
        var targetDistance: Float
        var ttl: TimeInterval?
        var elapsed: TimeInterval = 0
        var returnToSavedOnExpire: Bool = true
    }

    private(set) var activeLease: Lease?
    private var savedTarget: SIMD3<Float>?
    private var savedDistance: Float?
    private var isReturningToSaved: Bool = false

    /// Saved Mode 2 (Picture-World 2D canvas) state for soft focus easing.
    private var saved2DZoom: Float?
    private var saved2DPanUV: SIMD2<Float>?
    private var canvas2DElapsed: TimeInterval = 0
    private var isReturning2DToSaved: Bool = false

    var isActive: Bool {
        activeLease != nil || isReturningToSaved || isReturning2DToSaved
    }

    func focus(
        anchor: BodyBoneAnchor,
        distance: Float? = nil,
        ttl: TimeInterval? = 5.0,
        currentCamera: OrbitCamera
    ) {
        if savedTarget == nil {
            savedTarget = currentCamera.target
            savedDistance = currentCamera.distance
        }
        isReturningToSaved = false
        // A fresh lease re-baselines the 2D canvas easing from the next step.
        saved2DZoom = nil
        saved2DPanUV = nil
        canvas2DElapsed = 0
        isReturning2DToSaved = false
        let resolvedDist: Float = distance ?? {
            switch anchor {
            case .head: return 0.76
            case .rightHand, .leftHand: return 0.92
            case .chest: return 1.15
            case .feet: return 1.35
            case .world: return currentCamera.defaultDistance
            }
        }()
        activeLease = Lease(
            anchor: anchor,
            targetDistance: max(0.42, min(resolvedDist, 4.0)),
            ttl: ttl,
            elapsed: 0,
            returnToSavedOnExpire: ttl != nil
        )
        AppLogger.shared.info("CameraFocus", "Focus lease -> anchor=\(anchor.rawValue) dist=\(String(format: "%.2fm", resolvedDist)) ttl=\(ttl.map { String(format: "%.1fs", $0) } ?? "sustained")")
    }

    func releaseToSaved() {
        activeLease = nil
        if savedTarget != nil && savedDistance != nil {
            isReturningToSaved = true
        }
        if saved2DZoom != nil {
            isReturning2DToSaved = true
        }
    }

    /// User manual orbit/pan/zoom/reset always takes immediate P4 ownership.
    func cancelForUserControl() {
        if activeLease != nil || isReturningToSaved || isReturning2DToSaved {
            AppLogger.shared.debug("CameraFocus", "Yielded C8 camera focus lease to user control")
        }
        activeLease = nil
        isReturningToSaved = false
        savedTarget = nil
        savedDistance = nil
        saved2DZoom = nil
        saved2DPanUV = nil
        canvas2DElapsed = 0
        isReturning2DToSaved = false
    }

    /// Pure Mode 2 (Picture-World) soft focus easing on the 2D canvas window.
    ///
    /// Eases `zoom` toward an anchor-dependent target (head 1.80, hands 2.00, chest 1.45, world 1.0)
    /// and `panUV` toward the anchor's projected image offset `(uv - 0.5)` while a lease is active,
    /// then eases back to the state saved on the first 2D step once the lease TTL expires.
    /// Deliberately free of Spatial/AppKit types so `Core` keeps zero upward dependencies.
    func step2DCanvasFocus(
        dt: TimeInterval,
        targetImageUV: SIMD2<Float>?,
        currentZoom: Float,
        currentPanUV: SIMD2<Float>
    ) -> (zoom: Float, panUV: SIMD2<Float>)? {
        let step = Float(max(0.0, min(dt, 0.1)))
        guard step > 0 else { return nil }

        if let lease = activeLease {
            if saved2DZoom == nil {
                saved2DZoom = currentZoom
                saved2DPanUV = currentPanUV
            }
            canvas2DElapsed += Double(step)
            let targetZoom: Float = {
                switch lease.anchor {
                case .head: return 1.80
                case .leftHand, .rightHand: return 2.00
                case .chest: return 1.45
                case .feet, .world: return 1.0
                }
            }()
            let targetPan = targetImageUV.map { SIMD2<Float>($0.x - 0.5, $0.y - 0.5) } ?? .zero
            let alpha = 1.0 - exp(-5.2 * step)
            let zoom = currentZoom + (targetZoom - currentZoom) * alpha
            let pan = simd_mix(currentPanUV, targetPan, SIMD2<Float>(repeating: alpha))

            if let ttl = lease.ttl, canvas2DElapsed >= ttl {
                activeLease = nil
                isReturning2DToSaved = true
                // The 3D camera lease path never ran in Picture-World; drop its stale snapshot so a
                // later desktop-mode focus re-baselines from the live camera.
                savedTarget = nil
                savedDistance = nil
            }
            return (zoom, pan)
        }

        guard isReturning2DToSaved, let savedZoom = saved2DZoom, let savedPan = saved2DPanUV else {
            return nil
        }
        let alpha = 1.0 - exp(-4.2 * step)
        let zoom = currentZoom + (savedZoom - currentZoom) * alpha
        let pan = simd_mix(currentPanUV, savedPan, SIMD2<Float>(repeating: alpha))
        if abs(zoom - savedZoom) < 0.01 && simd_length(pan - savedPan) < 0.004 {
            isReturning2DToSaved = false
            saved2DZoom = nil
            saved2DPanUV = nil
            canvas2DElapsed = 0
            return (savedZoom, savedPan)
        }
        return (zoom, pan)
    }

    /// Snaps immediately for deterministic headless CLI snapshots.
    func snapImmediate(
        camera: inout OrbitCamera,
        model: VRMModel?,
        fallbackRoot: SIMD3<Float>
    ) {
        guard let lease = activeLease else { return }
        camera.target = lease.anchor.resolveWorldPosition(model: model, fallbackRoot: fallbackRoot)
        camera.distance = lease.targetDistance
    }

    func step(
        dt: TimeInterval,
        camera: inout OrbitCamera,
        model: VRMModel?,
        fallbackRoot: SIMD3<Float>
    ) {
        let clampedDt = Float(max(0.0, min(dt, 0.1)))
        guard clampedDt > 0 else { return }

        if var lease = activeLease {
            lease.elapsed += Double(clampedDt)
            let desiredTarget = lease.anchor.resolveWorldPosition(model: model, fallbackRoot: fallbackRoot)
            let alpha = 1.0 - exp(-5.2 * clampedDt)
            camera.target = simd_mix(camera.target, desiredTarget, SIMD3<Float>(repeating: alpha))
            camera.distance += (lease.targetDistance - camera.distance) * alpha

            if let ttl = lease.ttl, lease.elapsed >= ttl {
                activeLease = nil
                if lease.returnToSavedOnExpire && savedTarget != nil {
                    isReturningToSaved = true
                } else {
                    savedTarget = nil
                    savedDistance = nil
                }
            } else {
                activeLease = lease
            }
            return
        }

        if isReturningToSaved, let tgt = savedTarget, let dist = savedDistance {
            let alpha = 1.0 - exp(-4.2 * clampedDt)
            camera.target = simd_mix(camera.target, tgt, SIMD3<Float>(repeating: alpha))
            camera.distance += (dist - camera.distance) * alpha
            if simd_length(camera.target - tgt) < 0.008 && abs(camera.distance - dist) < 0.015 {
                camera.target = tgt
                camera.distance = dist
                isReturningToSaved = false
                savedTarget = nil
                savedDistance = nil
            }
        }
    }
}

/// V1 Model-coupled full-body silhouette Rim Aura lease (zero `VRMMetalKit` modifications;
/// rendered via `PhotographyPostProcessor` using the shared character depth/alpha matte).
struct ModelRimAuraLease {
    var color: SIMD3<Float> = SIMD3<Float>(1.0, 0.68, 0.86)
    var intensity: Float = 0.0
    var ttl: Float = 0.0
    var elapsed: Float = 0.0
    var pulseHz: Float = 1.4

    var isActive: Bool {
        intensity > 0.001 && (ttl <= 0 || elapsed < ttl)
    }

    var effectiveStrength: Float {
        guard isActive else { return 0.0 }
        let fadeIn = min(elapsed / 0.25, 1.0)
        let fadeOut: Float
        if ttl > 0 {
            let rem = max(0.0, ttl - elapsed)
            fadeOut = min(rem / 0.55, 1.0)
        } else {
            fadeOut = 1.0
        }
        let pulse: Float = 0.82 + 0.18 * sin(elapsed * pulseHz * Float.pi * 2.0)
        return intensity * fadeIn * fadeOut * pulse
    }

    mutating func trigger(color: SIMD3<Float>, intensity: Float = 0.85, ttl: Float = 4.0) {
        self.color = color
        self.intensity = max(0.0, min(intensity, 1.5))
        self.ttl = max(0.0, ttl)
        self.elapsed = 0.0
    }

    mutating func clear() {
        self.intensity = 0.0
        self.ttl = 0.0
        self.elapsed = 0.0
    }

    mutating func advance(dt: TimeInterval) {
        guard isActive else { return }
        elapsed += Float(max(0.0, min(dt, 0.1)))
        if ttl > 0 && elapsed >= ttl {
            clear()
        }
    }

    static func colorFromName(_ name: String) -> SIMD3<Float> {
        switch name.lowercased() {
        case "sakura", "pink", "affection", "love":
            return SIMD3<Float>(1.00, 0.58, 0.80)
        case "gold", "warm", "joy", "star":
            return SIMD3<Float>(1.00, 0.84, 0.44)
        case "cyan", "ice", "calm", "magic":
            return SIMD3<Float>(0.48, 0.88, 1.00)
        case "violet", "purple", "mystery":
            return SIMD3<Float>(0.76, 0.56, 1.00)
        case "emerald", "mint", "heal":
            return SIMD3<Float>(0.42, 0.98, 0.72)
        case "crimson", "red", "angry":
            return SIMD3<Float>(1.00, 0.34, 0.46)
        default:
            return SIMD3<Float>(1.00, 0.76, 0.88)
        }
    }
}

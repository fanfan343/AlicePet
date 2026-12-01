import AppKit
import Foundation
import VRMMetalKit
import simd

/// Pointer-driven tactile reactions (head pats, cheek pokes, body taps) plus non-ARDY
/// procedural life (weight shift, drag inertia). Everything derives from humanoid bone
/// world transforms, so any VRM 0.0 / 1.0 avatar works without per-model configuration.
@MainActor
final class TactileInteractionController {
    enum HitZone { case headTop, cheek, body }
    enum Action { case headPat, cheekPoke, bodyTap }

    struct Interaction {
        let action: Action
        let worldPoint: SIMD3<Float>
        /// Recipe id or preset name resolved here; `nil` means "no expression change".
        let expressionName: String?
    }

    /// Critically damped 1D spring (smooth-damp style) for tiny additive motions.
    private struct Spring1D {
        var value: Float = 0
        var target: Float = 0
        var velocity: Float = 0
        var smoothTime: Float = 0.18

        mutating func step(dt: Float) {
            guard dt > 0 else { return }
            let omega = 2.0 / max(smoothTime, 0.0001)
            let x = omega * dt
            let expTerm = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x)
            let change = value - target
            let temp = (velocity + omega * change) * dt
            velocity = (velocity - omega * temp) * expTerm
            value = target + (change + temp) * expTerm
        }
    }

    // MARK: - Pat / poke state

    private var patPitchSpring = Spring1D(smoothTime: 0.16)
    private var patRollSpring = Spring1D(smoothTime: 0.16)
    private var dragLeanRollSpring = Spring1D(smoothTime: 0.38)
    private var weightShiftXSpring = Spring1D(smoothTime: 0.95)
    private var weightShiftRollSpring = Spring1D(smoothTime: 0.95)
    private var weightShiftHeadTiltSpring = Spring1D(smoothTime: 0.95)
    private var weightShiftTimer: TimeInterval = 0
    private var weightShiftSide: Int = 0

    private var patActiveTimer: TimeInterval = 0
    private var patTargetRoll: Float = 0
    private var patTargetPitch: Float = 0
    private var patRubAccumulated: CGFloat = 0
    private var lastHoverPoint: NSPoint?
    private var lastHoverTime: TimeInterval = 0
    private var lastPatTriggerTime: TimeInterval = 0

    private var activeTempExpressionRemaining: TimeInterval = 0
    private var lastPokeExpressionID: String?
    private var lastAppliedExpressionName: String?

    private var lastProjectedHeadX: CGFloat?
    private var lastPointerX: CGFloat = 0

    // MARK: - Hit testing

    func hitTest(viewPoint: NSPoint, viewSize: CGSize, model: VRMModel,
                 viewProj: simd_float4x4) -> (zone: HitZone, worldPoint: SIMD3<Float>) {
        let headPos = Self.worldPosition(of: .head, in: model) ?? SIMD3<Float>(0, 1.25, 0)
        let neckPos = Self.worldPosition(of: .neck, in: model) ?? (headPos - SIMD3<Float>(0, 0.12, 0))
        let headCenter = headPos + SIMD3<Float>(0, 0.055, 0)
        let headRadius = max(0.085, simd_distance(neckPos, headPos) * 1.45)

        var right = SIMD3<Float>(1, 0, 0)
        if let idx = model.humanoid?.getBoneNode(.head), idx < model.nodes.count {
            let col = model.nodes[idx].worldMatrix.columns.0
            let axis = SIMD3<Float>(col.x, col.y, col.z)
            if simd_length(axis) > 1e-5 {
                right = simd_normalize(axis)
            }
        }

        let center2D = Self.project(headCenter, viewProj: viewProj, viewSize: viewSize)
        let edge2D = Self.project(headCenter + right * headRadius, viewProj: viewProj, viewSize: viewSize)
        let pixelRadius = max(2.0, sqrt((edge2D.x - center2D.x) * (edge2D.x - center2D.x)
            + (edge2D.y - center2D.y) * (edge2D.y - center2D.y)))

        let dx = viewPoint.x - center2D.x
        let dy = viewPoint.y - center2D.y
        let distance = sqrt(dx * dx + dy * dy)

        lastProjectedHeadX = center2D.x
        lastPointerX = viewPoint.x

        if dy >= 0.12 * pixelRadius && distance <= 1.45 * pixelRadius {
            return (.headTop, headCenter + SIMD3<Float>(0, headRadius * 0.75, 0.04))
        }
        if dy > -0.85 * pixelRadius && dy < 0.12 * pixelRadius && distance <= 1.10 * pixelRadius {
            return (.cheek, headCenter + SIMD3<Float>(0, -0.02, 0.08))
        }

        let chest = Self.worldPosition(of: .chest, in: model)
            ?? Self.worldPosition(of: .spine, in: model)
            ?? (headCenter + SIMD3<Float>(0, -0.30, 0.08))
        return (.body, chest)
    }

    // MARK: - Pointer entry points

    func handleClick(viewPoint: NSPoint, viewSize: CGSize, model: VRMModel,
                     viewProj: simd_float4x4, faceRecipeIDs: [String]) -> Interaction? {
        let now = CACurrentMediaTime()
        let hit = hitTest(viewPoint: viewPoint, viewSize: viewSize, model: model, viewProj: viewProj)

        switch hit.zone {
        case .headTop:
            guard now - lastPatTriggerTime >= 0.30 else { return nil }
            return makeHeadPat(at: hit.worldPoint, now: now, faceRecipeIDs: faceRecipeIDs)

        case .cheek, .body:
            // Cheek-poke expression switching disabled by user preference; keep clean click VFX only.
            return Interaction(action: .bodyTap, worldPoint: hit.worldPoint, expressionName: nil)
        }
    }

    func handleHover(viewPoint: NSPoint, viewSize: CGSize, model: VRMModel,
                     viewProj: simd_float4x4, faceRecipeIDs: [String]) -> Interaction? {
        let now = CACurrentMediaTime()
        let hit = hitTest(viewPoint: viewPoint, viewSize: viewSize, model: model, viewProj: viewProj)

        guard hit.zone == .headTop else {
            patRubAccumulated = 0
            lastHoverPoint = viewPoint
            lastHoverTime = now
            return nil
        }

        if let last = lastHoverPoint, now - lastHoverTime < 0.35 {
            let dx = viewPoint.x - last.x
            let dy = viewPoint.y - last.y
            patRubAccumulated += sqrt(dx * dx + dy * dy)
        } else {
            patRubAccumulated = 0
        }
        lastHoverPoint = viewPoint
        lastHoverTime = now

        guard patRubAccumulated > 28, now - lastPatTriggerTime >= 0.65 else { return nil }
        return makeHeadPat(at: hit.worldPoint, now: now, faceRecipeIDs: faceRecipeIDs)
    }

    private func makeHeadPat(at worldPoint: SIMD3<Float>, now: TimeInterval, faceRecipeIDs: [String]) -> Interaction {
        patActiveTimer = 0.65
        patTargetPitch = 0.11
        let cursorLeft = lastPointerX < (lastProjectedHeadX ?? lastPointerX)
        patTargetRoll = cursorLeft ? 0.14 : -0.14
        patRubAccumulated = 0
        lastPatTriggerTime = now

        let name = Self.pickHeadPatExpression(from: faceRecipeIDs)
        // `nil` means PetController applies `.happy`; record the effective name for smooth auto-relax.
        beginTempExpression(name ?? "happy", ttl: 2.8)
        return Interaction(action: .headPat, worldPoint: worldPoint, expressionName: name)
    }

    // MARK: - Temporary expression expiry

    /// Current smooth fade-out weight `[0, 1]` during the final `0.55s` of a temporary pat expression.
    var tempExpressionWeight: Float {
        let fadeDuration: TimeInterval = 0.55
        guard activeTempExpressionRemaining > 0 else { return 0 }
        if activeTempExpressionRemaining >= fadeDuration { return 1.0 }
        let t = Float(activeTempExpressionRemaining / fadeDuration)
        return t * t * (3.0 - 2.0 * t)
    }

    /// True while a temporary pat expression is actively fading out toward default neutral.
    var isFadingTempExpression: Bool {
        activeTempExpressionRemaining > 0 && activeTempExpressionRemaining < 0.55
    }

    /// Decrements the temporary pat expression TTL. Returns `true` exactly once when it lapses.
    func tickTempExpressionExpiry(dt: TimeInterval) -> Bool {
        guard activeTempExpressionRemaining > 0 else { return false }
        activeTempExpressionRemaining = max(0, activeTempExpressionRemaining - dt)
        return activeTempExpressionRemaining == 0
    }

    /// True when the currently shown expression is still the one this controller set.
    func ownsExpression(named currentName: String?) -> Bool {
        guard let last = lastAppliedExpressionName, let currentName else { return false }
        return currentName.lowercased() == last.lowercased()
    }

    private func beginTempExpression(_ name: String?, ttl: TimeInterval) {
        lastAppliedExpressionName = name
        activeTempExpressionRemaining = ttl
    }

    // MARK: - Window drag inertia

    private var dragWindVelocity = SIMD3<Float>.zero
    private var isDrivingSpringBoneWind = false

    func recordWindowDrag(dx: Float, dy: Float) {
        let target = SIMD3<Float>(-dx * 0.012, -dy * 0.008, 0)
        let limited = Self.clamped(target, maxLength: 0.45)
        dragWindVelocity += (limited - dragWindVelocity) * 0.35
        dragWindVelocity = Self.clamped(dragWindVelocity, maxLength: 0.45)
    }

    func applySpringBoneInertia(to model: VRMModel, dt: TimeInterval) {
        guard dt > 0 else { return }
        dragWindVelocity *= Float(exp(-dt * 6.5))
        let magnitude = simd_length(dragWindVelocity)

        if magnitude > 0.005 {
            model.springBoneGlobalParams?.windDirection = dragWindVelocity / magnitude
            model.springBoneGlobalParams?.windAmplitude = magnitude
            isDrivingSpringBoneWind = true
        } else if isDrivingSpringBoneWind {
            // Only zero the channel we drove; leave other wind drivers untouched.
            dragWindVelocity = .zero
            model.springBoneGlobalParams?.windAmplitude = 0
            isDrivingSpringBoneWind = false
        }
    }

    // MARK: - Procedural life

    func applyProceduralLife(
        to model: VRMModel,
        activeBodySource: AnimationMixer.BodyLayerSource,
        poseMode: PetPoseMode,
        dt: TimeInterval
    ) {
        guard dt > 0 else { return }
        let dtF = Float(min(dt, 0.1))

        patActiveTimer = max(0, patActiveTimer - dt)
        if patActiveTimer == 0 {
            patTargetPitch = 0
            patTargetRoll = 0
        }
        patPitchSpring.target = patTargetPitch
        patRollSpring.target = patTargetRoll
        patPitchSpring.step(dt: dtF)
        patRollSpring.step(dt: dtF)

        if abs(patPitchSpring.value) > 1e-4 {
            Self.addRotation(bone: .head, axis: SIMD3<Float>(1, 0, 0), angle: patPitchSpring.value, model: model)
            Self.addRotation(bone: .neck, axis: SIMD3<Float>(1, 0, 0), angle: patPitchSpring.value * 0.35, model: model)
        }
        if abs(patRollSpring.value) > 1e-4 {
            Self.addRotation(bone: .head, axis: SIMD3<Float>(0, 0, 1), angle: patRollSpring.value, model: model)
            Self.addRotation(bone: .neck, axis: SIMD3<Float>(0, 0, 1), angle: patRollSpring.value * 0.30, model: model)
        }

        // Torso leans gently opposite to the window drag, as if inertia caught her.
        dragLeanRollSpring.target = min(max(-dragWindVelocity.x * 0.16, -0.07), 0.07)
        dragLeanRollSpring.step(dt: dtF)
        if abs(dragLeanRollSpring.value) > 1e-4 {
            Self.addRotation(bone: .spine, axis: SIMD3<Float>(0, 0, 1), angle: dragLeanRollSpring.value * 0.6, model: model)
            Self.addRotation(bone: .chest, axis: SIMD3<Float>(0, 0, 1), angle: dragLeanRollSpring.value, model: model)
        }

        // Weight shift only decorates the authored stand pose; never fight ARDY / VRMA / sit.
        let weightShiftAllowed = (activeBodySource == .authorPose && poseMode == .stand)
        if weightShiftAllowed {
            weightShiftTimer -= dt
            if weightShiftTimer <= 0 {
                weightShiftSide = Int.random(in: -1...1)
                weightShiftTimer = Double.random(in: 12...24)
            }
        }
        let shift = weightShiftAllowed ? Float(weightShiftSide) : 0
        weightShiftXSpring.target = shift * 0.016
        weightShiftRollSpring.target = shift * 0.042
        weightShiftHeadTiltSpring.target = shift * 0.055
        weightShiftXSpring.step(dt: dtF)
        weightShiftRollSpring.step(dt: dtF)
        weightShiftHeadTiltSpring.step(dt: dtF)

        if abs(weightShiftXSpring.value) > 1e-5,
           let hipsIdx = model.humanoid?.getBoneNode(.hips), hipsIdx < model.nodes.count {
            model.nodes[hipsIdx].translation.x += weightShiftXSpring.value
            model.nodes[hipsIdx].updateLocalMatrix()
        }
        if abs(weightShiftRollSpring.value) > 1e-4 {
            Self.addRotation(bone: .spine, axis: SIMD3<Float>(0, 0, 1), angle: -weightShiftRollSpring.value * 0.55, model: model)
            Self.addRotation(bone: .chest, axis: SIMD3<Float>(0, 0, 1), angle: -weightShiftRollSpring.value * 0.45, model: model)
        }
        if abs(weightShiftHeadTiltSpring.value) > 1e-4 {
            Self.addRotation(bone: .head, axis: SIMD3<Float>(0, 0, 1), angle: weightShiftHeadTiltSpring.value, model: model)
        }
    }

    // MARK: - Expression selection

    private static func pickHeadPatExpression(from recipes: [String]) -> String? {
        let ids = recipes.map { $0.lowercased() }
        if let smile = ids.first(where: { $0.contains("smile2") }) { return smile }
        if let happy = ids.first(where: { $0.contains("happy") }) { return happy }
        return nil
    }

    private static let pokePreference = [
        "pout", "flustered", "jito", "wink_sparkle", "blank", "smug", "cry",
        "doya", "wink_l", "wink_r", "sparkle", "soft_smile",
    ]
    private static let pokePresetFallbacks = ["happy", "surprised", "angry", "sad", "relaxed"]
    private static func pickPokeExpression(from recipes: [String], avoiding lastID: String?) -> String {
        let expressive = recipes.filter { id in pokePreference.contains { id.lowercased().contains($0) } }
        let pool = expressive.isEmpty ? recipes : expressive
        let nonRepeating = pool.filter { $0 != lastID }
        let candidates = nonRepeating.isEmpty ? pool : nonRepeating
        if let pick = candidates.randomElement() { return pick }
        let presets = pokePresetFallbacks.filter { $0 != lastID }
        return (presets.isEmpty ? pokePresetFallbacks : presets).randomElement() ?? "surprised"
    }

    // MARK: - Math helpers

    private static func clamped(_ v: SIMD3<Float>, maxLength: Float) -> SIMD3<Float> {
        let length = simd_length(v)
        guard length > maxLength, length > 1e-6 else { return v }
        return v * (maxLength / length)
    }

    private static func project(_ world: SIMD3<Float>, viewProj: simd_float4x4, viewSize: CGSize) -> CGPoint {
        let clip = viewProj * SIMD4<Float>(world, 1)
        guard abs(clip.w) > 1e-5 else { return .zero }
        let ndcX = clip.x / clip.w
        let ndcY = clip.y / clip.w
        return CGPoint(x: CGFloat(ndcX * 0.5 + 0.5) * viewSize.width,
                       y: CGFloat(ndcY * 0.5 + 0.5) * viewSize.height)
    }

    private static func worldPosition(of bone: VRMHumanoidBone, in model: VRMModel) -> SIMD3<Float>? {
        guard let idx = model.humanoid?.getBoneNode(bone), idx >= 0, idx < model.nodes.count else { return nil }
        let col = model.nodes[idx].worldMatrix.columns.3
        return SIMD3<Float>(col.x, col.y, col.z)
    }

    private static func addRotation(bone: VRMHumanoidBone, axis: SIMD3<Float>, angle: Float, model: VRMModel) {
        guard abs(angle) > 1e-6,
              let idx = model.humanoid?.getBoneNode(bone),
              idx >= 0, idx < model.nodes.count else { return }
        let q = simd_quatf(angle: angle, axis: simd_normalize(axis))
        let node = model.nodes[idx]
        node.rotation = simd_normalize(node.rotation * q)
        node.updateLocalMatrix()
    }
}

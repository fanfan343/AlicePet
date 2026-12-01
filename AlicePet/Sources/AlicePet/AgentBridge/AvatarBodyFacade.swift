import Foundation
import VRMMetalKit

/// Clean semantic facade bridging external AI Agents (HTTP loopback, MCP, ZeroClaw, or future
/// native Swift agent loops) to AlicePet's Body and Spatial subsystems without exposing AppKit/UI
/// or internal renderer details.
@MainActor
final class AvatarBodyFacade {
    typealias CommandResponse = (status: Int, payload: [String: Any], summary: String)

    private weak var controller: PetController?
    private let discoverScenes: () -> [URL]
    private let notifyUIChanged: () -> Void

    init(
        controller: PetController,
        discoverScenes: @escaping () -> [URL],
        notifyUIChanged: @escaping () -> Void
    ) {
        self.controller = controller
        self.discoverScenes = discoverScenes
        self.notifyUIChanged = notifyUIChanged
    }

    var isPictureWorldActive: Bool {
        controller?.isPictureWorldActive ?? false
    }

    /// JSON-ready frame-pacing / GPU / memory snapshot for `GET /perf`.
    func performancePayload() -> [String: Any] {
        guard let controller else {
            return ["ok": false, "error": "Controller unavailable"]
        }
        return controller.performanceProfiler.jsonPayload()
    }

    func statePayload() -> [String: Any] {
        guard let controller else {
            return ["ok": false, "error": "Controller unavailable"]
        }
        let sceneState = controller.currentAvatarSceneState()
        let stateDict: [String: Any] = (try? JSONSerialization.jsonObject(with: JSONEncoder().encode(sceneState))) as? [String: Any] ?? [:]
        let emotionSnap = controller.emotionStateMachine.snapshot()
        let emotionDict: [String: Any] = (try? JSONSerialization.jsonObject(with: JSONEncoder().encode(emotionSnap))) as? [String: Any] ?? [:]

        let anchors: [[String: Any]] = (controller.pictureWorldRenderer.config?.anchors ?? []).map { a in
            [
                "id": a.id,
                "label": a.label,
                "kind": a.kind,
                "seatHeight": a.seatHeight ?? 0,
                "facingYawDeg": round(Double(a.facingYawRad * 180 / .pi)),
            ]
        }
        let scenes = discoverScenes().map { $0.lastPathComponent }

        return [
            "ok": true,
            "modelProfile": controller.activeProfile.id,
            "isPictureWorldActive": controller.isPictureWorldActive,
            "isGaussianSplatActive": controller.pictureWorldRenderer.hasActiveGaussianSplat,
            "isTransparentBackground": controller.pictureWorldRenderer.isEmptyTransparentMode,
            "poseMode": controller.poseMode.rawValue,
            "activeVRMA": controller.activeVRMAName ?? "",
            "speechGesturesEnabled": controller.animationMixer.speechGestureLayer.enabled,
            "sceneName": controller.pictureWorldRenderer.config?.name ?? "",
            "sceneFolder": controller.pictureWorldRenderer.sceneFolderURL?.path ?? "",
            "sceneState": stateDict,
            "emotion": emotionDict,
            "anchors": anchors,
            "availableScenes": scenes,
        ]
    }

    /// `POST /reload` — hot-reloads `profiles/*.json`, `animations.json`, expression recipes & the
    /// VFX material cache so config/pose/VFX tuning never needs a Swift rebuild.
    func reloadRuntimeConfigs() -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        let summary = controller.reloadRuntimeConfigs()
        notifyUIChanged()
        return (200, ["ok": true, "summary": summary], summary)
    }

    func observe(outputPath: String?) async -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        let outURL = URL(fileURLWithPath: outputPath ?? "/tmp/alicepet_observe.png")
        let snapW: Int
        let snapH: Int
        if controller.isPictureWorldActive, let cfg = controller.pictureWorldRenderer.config {
            let scale = min(1.0, 1024.0 / Double(max(cfg.imageWidth, cfg.imageHeight)))
            snapW = max(320, Int((Double(cfg.imageWidth) * scale).rounded()))
            snapH = max(240, Int((Double(cfg.imageHeight) * scale).rounded()))
        } else {
            snapW = 640
            snapH = 900
        }
        do {
            try await controller.renderSnapshot(to: outURL, width: snapW, height: snapH, applyBaseState: false)
            var payload = statePayload()
            payload["liveImagePath"] = outURL.path
            if let folder = controller.pictureWorldRenderer.sceneFolderURL {
                payload["roomBackgroundPath"] = folder.appendingPathComponent("bg.png").path
            }
            return (200, payload, "snapshot=\(outURL.path) (\(snapW)x\(snapH))")
        } catch {
            return (500, ["ok": false, "error": error.localizedDescription], "observe_failed")
        }
    }

    func applyLook(
        pose: String?,
        hand: String?,
        emotion: String?,
        intensity: Float,
        expression: String?
    ) -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        var applied: [String] = []
        if let pose, let mode = PetPoseMode(rawValue: pose) {
            controller.setPoseMode(mode)
            applied.append("pose=\(pose)")
        }
        if let hand, let preset = HandGesturePreset(rawValue: hand) {
            controller.setHandGesture(preset, side: .both)
            applied.append("hand=\(hand)")
        }
        if let emotion {
            let snap = controller.emotionStateMachine.applyImpulse(emotion: emotion, intensity: intensity)
            if expression == nil {
                controller.setPresetMood(controller.emotionStateMachine.recommendedVRMExpression)
            }
            // Push the fresh mood into any live Audio2Face-3D speech stream immediately.
            controller.syncEmotionToAudioFaceIfNeeded()
            applied.append("emotion=\(snap.dominantEmotion)(\(snap.dominantIntensity))")
        }
        if let expression {
            if expression.lowercased() == "neutral" {
                controller.setPresetMood(nil)
            } else {
                controller.applyExpression(named: expression, weight: 1.0)
            }
            applied.append("expr=\(expression)")
        }
        notifyUIChanged()
        let emotionSnap = controller.emotionStateMachine.snapshot()
        let emoDict: [String: Any] = (try? JSONSerialization.jsonObject(with: JSONEncoder().encode(emotionSnap))) as? [String: Any] ?? [:]
        return (200, ["ok": true, "applied": applied, "emotion": emoDict], applied.joined(separator: " "))
    }

    func controlArdy(
        action: String,
        prompt: String?,
        cfg: Double?,
        lifecycle: String? = nil,
        duration: TimeInterval? = nil
    ) -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        if action == "stop" {
            controller.stopArdyMotionTest()
            notifyUIChanged()
            return (200, ["ok": true, "ardyActive": false], "ardy=stop")
        }
        let weight = cfg ?? controller.localArdyService.cfgWeight
        let cleanedPrompt = prompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let mode = (lifecycle ?? (action == "posture" ? "sustained" : (duration != nil ? "oneshot" : "sustained"))).lowercased()
        let isOneShotPerformance = mode == "oneshot" || action == "oneshot" || action == "perform"
        // One-shot upper-body performances must not force her to stand up from a chair/sofa.
        if !isOneShotPerformance, controller.sceneActionController.phase != .idle {
            controller.standUpFromSceneSeat(stopArdy: false)
        }
        let started: Bool
        if isOneShotPerformance {
            let dur = duration ?? 3.5
            started = controller.performArdyAction(prompt: cleanedPrompt, duration: dur, cfg: weight)
        } else if !cleanedPrompt.isEmpty {
            started = controller.setArdyPosture(prompt: cleanedPrompt, cfg: weight)
        } else {
            started = controller.localArdyActive || controller.startArdyMotionTest()
        }
        notifyUIChanged()
        return (
            started ? 200 : 500,
            [
                "ok": started,
                "ardyActive": started,
                "lifecycle": mode,
                "prompt": controller.localArdyService.currentPrompt,
            ],
            "ardy=\(action)(\(mode)) ok=\(started)"
        )
    }

    func controlVFX(
        action: String,
        effect: String?,
        anchor: String?,
        ttl: Float?,
        scale: Float?,
        color: String?,
        intensity: Float?
    ) -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        switch action.lowercased() {
        case "clear", "stop":
            controller.manekiVFXRenderer.clear()
            controller.photographyPostProcessor.rimAuraLease.clear()
            notifyUIChanged()
            return (200, ["ok": true, "activeEffects": []], "vfx=clear")

        case "rim_aura", "aura":
            let colorName = color ?? "sakura"
            let strength = intensity ?? 0.85
            let dur = ttl ?? 4.0
            controller.triggerModelRimAura(colorName: colorName, intensity: strength, ttl: dur)
            notifyUIChanged()
            return (200, ["ok": true, "rimAura": colorName, "ttl": dur], "vfx=rim_aura(\(colorName))")

        default:
            guard let effectName = effect, let url = ManekiVFXRenderer.resolveEffectURL(named: effectName) else {
                let avail = ManekiVFXRenderer.discoverEffects().map { $0.deletingPathExtension().deletingPathExtension().lastPathComponent }
                return (400, ["ok": false, "error": "Unknown VFX effect", "available": avail], "vfx_not_found")
            }
            let boneAnchor = anchor.flatMap { BodyBoneAnchor(rawValue: $0) } ?? .world
            do {
                let summary = try controller.manekiVFXRenderer.spawnEffect(
                    from: url,
                    anchor: boneAnchor,
                    ttl: ttl,
                    scale: scale ?? 1.0,
                    replaceExisting: false
                )
                controller.notifyUserInteraction()
                notifyUIChanged()
                return (200, ["ok": true, "summary": summary, "activeEffects": controller.manekiVFXRenderer.activeEffectNames], "vfx=spawn(\(effectName)@\(boneAnchor.rawValue))")
            } catch {
                return (400, ["ok": false, "error": error.localizedDescription], "vfx_spawn_failed")
            }
        }
    }

    func controlCameraFocus(anchor: String?, distance: Float?, ttl: TimeInterval?, reset: Bool) -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        if reset {
            controller.cameraFocusController.releaseToSaved()
            notifyUIChanged()
            return (200, ["ok": true, "focus": "released"], "camera_focus=reset")
        }
        guard let anchor, let boneAnchor = BodyBoneAnchor(rawValue: anchor) else {
            return (400, ["ok": false, "error": "Invalid anchor (use head/rightHand/leftHand/chest/feet/world)"], "invalid_anchor")
        }
        controller.focusCamera(anchor: boneAnchor, distance: distance, ttl: ttl)
        return (200, ["ok": true, "anchor": boneAnchor.rawValue], "camera_focus=\(boneAnchor.rawValue)")
    }

    func controlVRMA(action: String, path: String?, loop: Bool, speed: Float) -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        if action == "stop" {
            controller.stopVRMA()
            notifyUIChanged()
            return (200, ["ok": true, "vrmaActive": false], "vrma=stop")
        }
        guard let path, !path.isEmpty else {
            return (400, ["ok": false, "error": "Missing .vrma path"], "missing_vrma_path")
        }
        do {
            _ = try controller.playVRMA(from: URL(fileURLWithPath: path), loop: loop, speed: speed)
            notifyUIChanged()
            return (200, ["ok": true, "vrmaActive": true, "clip": controller.activeVRMAName ?? ""], "vrma=play clip=\(controller.activeVRMAName ?? "")")
        } catch {
            return (400, ["ok": false, "error": error.localizedDescription], "vrma_failed")
        }
    }

    func loadScene(target: String?) -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        guard let target, !target.isEmpty else {
            return (400, ["ok": false, "error": "Missing scene"], "missing_scene")
        }
        let lower = target.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lower == "empty" || lower == "transparent" || lower == "empty_transparent" {
            controller.loadEmptyTransparentPictureWorld()
            return (200, statePayload(), "loaded=empty_transparent")
        }
        let candidateURL: URL
        if target.hasPrefix("/") {
            candidateURL = URL(fileURLWithPath: target)
        } else if let match = discoverScenes().first(where: { $0.lastPathComponent == target }) {
            candidateURL = match
        } else {
            candidateURL = AppPaths.scenesDirectory().appendingPathComponent(target, isDirectory: true)
        }
        do {
            try controller.loadPictureWorld(from: candidateURL)
            return (200, statePayload(), "loaded=\(candidateURL.lastPathComponent)")
        } catch {
            return (400, ["ok": false, "error": error.localizedDescription], "load_failed")
        }
    }

    func exitScene() -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        controller.exitPictureWorld()
        return (200, ["ok": true, "mode": "desktop_pet"], "exited_picture_world")
    }

    func walkAndSit(anchorId: String?) -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        guard let anchorId, !anchorId.isEmpty else {
            return (400, ["ok": false, "error": "Missing anchorId"], "missing_anchorId")
        }
        let ok = controller.walkToSceneAnchorAndSit(anchorId: anchorId)
        return (ok ? 200 : 400, ["ok": ok, "anchorId": anchorId], "walk_sit=\(anchorId) ok=\(ok)")
    }

    func standUp(stopArdy: Bool) -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        controller.standUpFromSceneSeat(stopArdy: stopArdy)
        return (200, ["ok": true], "stand_up stopArdy=\(stopArdy)")
    }

    func registerAnchors(rawItems: [[String: Any]]?) -> CommandResponse {
        guard let controller else {
            return (500, ["ok": false, "error": "Controller unavailable"], "no_controller")
        }
        guard controller.isPictureWorldActive else {
            return (400, ["ok": false, "error": "Picture-World is not active"], "no_scene")
        }
        guard let rawItems, !rawItems.isEmpty else {
            return (400, ["ok": false, "error": "Missing non-empty anchors array"], "missing_anchors")
        }
        let specs: [PetController.UVAnchorSpec] = rawItems.compactMap { item in
            guard let id = item["id"] as? String,
                  let label = item["label"] as? String,
                  let u = (item["u"] as? NSNumber)?.floatValue,
                  let v = (item["v"] as? NSNumber)?.floatValue else { return nil }
            return PetController.UVAnchorSpec(
                id: id,
                label: label,
                kind: (item["kind"] as? String) ?? "seat",
                u: u,
                v: v,
                facingYawDeg: (item["facingYawDeg"] as? NSNumber)?.floatValue
            )
        }
        do {
            let saved = try controller.registerSceneAnchorsFromUV(specs)
            notifyUIChanged()
            return (
                200,
                ["ok": true, "savedCount": saved.count, "anchors": saved.map { ["id": $0.id, "label": $0.label, "seatHeight": $0.seatHeight ?? 0] }],
                "registered=\(saved.count)"
            )
        } catch {
            return (400, ["ok": false, "error": error.localizedDescription], "register_failed")
        }
    }
}

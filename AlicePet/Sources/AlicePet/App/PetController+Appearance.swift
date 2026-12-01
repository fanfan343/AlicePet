import Foundation
import QuartzCore
import VRMMetalKit
import simd

extension PetController {
    // MARK: - Lighting, Pose, Props, Hand Gestures & Outfits

    func setLightingPreset(_ preset: LightingPreset) {
        lightingPreset = preset
        applyLightingAndOutline()
        notifyUserInteraction()
        AppLogger.shared.info("LookDev", "Switched lightingPreset=\(preset.rawValue)")
    }

    func setOutlineStyle(_ style: OutlineStyle) {
        outlineStyle = style
        applyLightingAndOutline()
        notifyUserInteraction()
        AppLogger.shared.info("LookDev", "Switched outlineStyle=\(style.rawValue)")
    }

    func setPhotographyPreset(_ preset: PhotographyPreset) {
        photographyPostProcessor.preset = preset
        applyLightingAndOutline()
        notifyUserInteraction()
        AppLogger.shared.info("LookDev", "Switched photographyPreset=\(preset.rawValue)")
    }

    @discardableResult
    func setCustomLUT(url: URL?) -> Bool {
        let ok = photographyPostProcessor.loadCustomLUT(url: url)
        notifyUserInteraction()
        return ok
    }

    func applyLightingAndOutline() {
        let harmony = pictureWorldRenderer.hasOpaqueBackground
            ? photographyPostProcessor.preset.params.autoEnvHarmony
            : 0.0
        LightingConfigurator.apply(
            preset: lightingPreset,
            outline: outlineStyle,
            environmentPalette: pictureWorldRenderer.environmentPalette,
            harmonyStrength: harmony,
            to: renderer
        )
    }

    func setPoseMode(_ mode: PetPoseMode) {
        let elapsed = Float(CACurrentMediaTime() - startTime)
        poseController.setPoseMode(mode, at: elapsed)
        syncPropRendererMode()
        applyAllBodyAndOutfitState(settlePhysics: true)
        notifyUserInteraction()
        AppLogger.shared.info("Pose", "Switched poseMode=\(mode.rawValue), propMode=\(propRenderer.activePropMode.rawValue)")
    }

    func setHandGesture(_ preset: HandGesturePreset, side: HandSide = .both) {
        poseController.setHandGesture(preset, side: side)
        applyAllBodyAndOutfitState(settlePhysics: false)
        notifyUserInteraction()
        AppLogger.shared.info("Gesture", "Hand gesture updated: L=\(leftHandGesture.rawValue), R=\(rightHandGesture.rawValue)")
    }

    var hasAnyOutfitControls: Bool {
        activeProfile.resolvedOutfitToggles.contains { isOutfitToggleSupported($0) }
    }

    var hasHairStyleControls: Bool {
        activeProfile.hairStyles.values.contains { !$0.isEmpty }
    }

    func isOutfitToggleSupported(_ rule: OutfitToggleRule) -> Bool {
        if let nodeName = rule.nodeName, outfitNodeMeshes[nodeName] != nil {
            return true
        }
        if let morphs = rule.morphs,
           morphs.contains(where: { recipeStore.availableOutfitMorphKeys.contains($0.morphName) }) {
            return true
        }
        return false
    }

    func applyOutfitState() {
        guard let model else { return }

        let rules = activeProfile.resolvedOutfitToggles
        var changedVisibility = false
        for rule in rules {
            let enabled = outfitState.isEnabled(rule.id)
            if let nodeName = rule.nodeName,
               let entry = outfitNodeMeshes[nodeName],
               entry.nodeIndex < model.nodes.count {
                let expectedMesh: Int? = enabled ? entry.meshIndex : nil
                if model.nodes[entry.nodeIndex].mesh != expectedMesh {
                    model.nodes[entry.nodeIndex].mesh = expectedMesh
                    changedVisibility = true
                }
            }
        }
        if changedVisibility {
            let prev = renderer.cameraMode
            renderer.cameraMode = (prev == .thirdPerson) ? .firstPerson : .thirdPerson
            renderer.cameraMode = prev
        }

        if let exprCtrl = renderer.expressionController {
            for rule in rules {
                let enabled = outfitState.isEnabled(rule.id)
                for binding in rule.morphs ?? [] {
                    guard recipeStore.availableOutfitMorphKeys.contains(binding.morphName) else { continue }
                    let weight = enabled ? binding.onWeight : binding.offWeight
                    exprCtrl.setCustomExpressionWeight(
                        AssetRecipeStore.outfitMorphInternalPrefix + binding.morphName,
                        weight: weight
                    )
                }
            }
        }

        poseController.applyHairStyle(outfitState.hairStyle, profile: activeProfile, to: model)
        model.updateNodeTransforms()
        if !rules.isEmpty || hasHairStyleControls {
            AppLogger.shared.info(
                "Outfit",
                "Applied outfit (profile=\(activeProfile.id)): disabled=\(Array(outfitState.disabledToggleIDs).sorted()), hair=\(outfitState.hairStyle.rawValue)"
            )
        }
    }

    func syncPropRendererMode() {
        if let manualPropOverride {
            propRenderer.activePropMode = manualPropOverride
            return
        }
        switch poseMode {
        case .stand, .sit, .crouch, .prone:
            propRenderer.activePropMode = .none
        case .afkBook:
            propRenderer.activePropMode = .bookAndTea
        case .afkTea:
            propRenderer.activePropMode = .teaSetOnly
        }
    }

    func applyAllBodyAndOutfitState(settlePhysics: Bool, animTime: Float = 0) {
        guard let model else { return }
        poseController.applyAll(
            to: model,
            recipeStore: recipeStore,
            profile: activeProfile,
            hairStyle: outfitState.hairStyle,
            at: animTime
        )
        applyOutfitState()
        if pictureWorldRenderer.isActive {
            applySeatedUprightPostureIfNeeded()
            applyPictureWorldRootTransform()
        }
        if settlePhysics {
            settleSpringBonePhysics()
        }
    }

    /// Gently lifts torso & head upright when seated against a sofa/chair backrest (profile-driven).
    func applySeatedUprightPostureIfNeeded() {
        let uprightAdjust = activeProfile.seatedUprightAdjustments
        guard !uprightAdjust.isEmpty,
              sceneActionController.seatedAnchor != nil,
              let model,
              let humanoid = model.humanoid else { return }
        for (bone, pitchRad) in uprightAdjust {
            if let idx = humanoid.getBoneNode(bone), idx < model.nodes.count {
                let liftQ = simd_quatf(angle: pitchRad, axis: SIMD3<Float>(1, 0, 0))
                model.nodes[idx].rotation = simd_normalize(model.nodes[idx].rotation * liftQ)
                model.nodes[idx].updateLocalMatrix()
            }
        }
    }

    /// Resets and warms up SpringBone chains after instantaneous pose teleports (e.g. stand -> sit).
    func settleSpringBonePhysics(warmupSteps: Int = 24) {
        guard springBoneEnabled, model != nil else { return }
        renderer.resetPhysics()
        renderer.warmupPhysics(steps: warmupSteps)
    }

    // MARK: - Expressions

    func setPresetMood(_ preset: VRMExpressionPreset?) {
        expressionMixer.setPresetMood(preset, on: renderer)
        notifyUserInteraction()
    }

    func setCustomExpression(_ name: String, weight: Float = 1.0) {
        expressionMixer.setCustomExpression(name, weight: weight, on: renderer)
        notifyUserInteraction()
    }

    func applyExpression(named query: String, weight: Float = 1.0) {
        expressionMixer.applyExpression(named: query, weight: weight, on: renderer, recipeStore: recipeStore)
        notifyUserInteraction()
    }
}

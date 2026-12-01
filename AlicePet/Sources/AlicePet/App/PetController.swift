import AppKit
import CoreGraphics
import Foundation
import Metal
import MetalKit
import VRMMetalKit
import simd

@MainActor
final class PetController: NSObject, MTKViewDelegate {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let renderer: VRMRenderer
    let propRenderer: PropSceneRenderer
    let pictureWorldRenderer: PictureWorldRenderer
    let photographyPostProcessor: PhotographyPostProcessor
    let manekiVFXRenderer: ManekiVFXRenderer
    let sceneActionController = SceneActionController()
    let recipeStore = AssetRecipeStore()
    let poseController = PoseController()
    let expressionMixer = ExpressionMixer()
    let emotionStateMachine = EmotionStateMachine()
    let animationMixer = AnimationMixer()
    var vmcController: VMCTrackingController { animationMixer.externalChannel }
    let localMotionService = LocalMotionService()
    let localAudioFaceService = LocalAudioFaceService()
    let localArdyService = LocalArdyService()
    let headParallaxTracker = HeadParallaxTracker()
    let ardyLeaseController = ArdyMotionLeaseController()
    let cameraFocusController = CameraFocusController()
    let tactileController = TactileInteractionController()
    let performanceProfiler: PerformanceProfiler

    private(set) var model: VRMModel?
    private(set) var loadedModelURL: URL?
    private(set) var activeProfile: ModelProfile = .generic

    var camera = OrbitCamera()
    weak var hostView: MTKView?

    var springBoneEnabled: Bool = true {
        didSet { renderer.enableSpringBone = springBoneEnabled }
    }
    var idleBreathingEnabled: Bool = true

    var autoBlinkEnabled: Bool {
        get { expressionMixer.autoBlinkEnabled }
        set { expressionMixer.autoBlinkEnabled = newValue }
    }
    var eyeTrackingEnabled: Bool {
        get { expressionMixer.eyeTrackingEnabled }
        set {
            expressionMixer.eyeTrackingEnabled = newValue
            if !newValue && !vmcReceiving {
                renderer.lookAtController?.target = .forward
            }
        }
    }

    var poseMode: PetPoseMode { poseController.poseMode }
    var leftHandGesture: HandGesturePreset { poseController.leftHandGesture }
    var rightHandGesture: HandGesturePreset { poseController.rightHandGesture }
    var activePresetMood: VRMExpressionPreset? { expressionMixer.activePresetMood }
    var activeCustomExpression: String? { expressionMixer.activeCustomExpression }
    var faceDriver: ARKitFaceDriver { expressionMixer.faceDriver }

    var outfitState = OutfitState()
    var manualPropOverride: PropSceneRenderer.ActivePropMode? {
        didSet { syncPropRendererMode() }
    }
    var lightingPreset: LightingPreset = .animeSoftDay
    var outlineStyle: OutlineStyle = .off
    /// True while a Core ML room reconstruction is competing for the GPU, pinning render cadence down.
    var isCoreMLRoomBuilding: Bool = false {
        didSet {
            if oldValue != isCoreMLRoomBuilding { refreshFramePacing() }
        }
    }
    var framePacingMode: FramePacingMode = .adaptive {
        didSet {
            if framePacingMode != oldValue {
                AppLogger.shared.info("Perf", "Frame pacing mode -> \(framePacingMode.rawValue)")
            }
            updateFramePacing(force: true)
        }
    }

    var vmcActive: Bool { animationMixer.externalChannel.isListening }
    var vmcReceiving: Bool { animationMixer.externalChannel.isReceivingFrames }
    var localMotionActive: Bool { localMotionService.isRunning }
    var localAudioFaceActive: Bool { localAudioFaceService.isRunning }
    var localArdyActive: Bool { localArdyService.isRunning }
    var headParallaxActive: Bool { headParallaxTracker.isRunning }
    var photographyPreset: PhotographyPreset { photographyPostProcessor.preset }
    var onVMCStatusChanged: (() -> Void)?
    var onVMCError: ((String) -> Void)?
    var onPictureWorldChanged: (() -> Void)?
    var isPictureWorldActive: Bool { pictureWorldRenderer.isActive }
    /// Live spatial & perceptual state snapshot exposed for future LLM / agentic tool calls.
    var latestSceneState: AvatarSceneState?
    var onSceneStateUpdated: ((AvatarSceneState) -> Void)?

    var startTime: TimeInterval = CACurrentMediaTime()
    private var lastFrameTime: TimeInterval = CACurrentMediaTime()
    var lastSceneStateSampleTime: TimeInterval = 0
    var outfitNodeMeshes: [String: (nodeIndex: Int, meshIndex: Int)] = [:]

    // Lightweight periodic performance baseline sampler
    // Dynamic FPS power-saving state
    private var interactionBoostUntil: TimeInterval = CACurrentMediaTime() + FramePacingPolicy.defaultInteractionBoostSeconds
    private(set) var lastPacingDecision: FramePacingDecision?

    init(sampleCount: Int = 4) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else {
            throw NSError(domain: "AlicePet", code: 1, userInfo: [NSLocalizedDescriptionKey: "Metal device unavailable"])
        }
        self.device = device
        self.commandQueue = commandQueue
        self.performanceProfiler = PerformanceProfiler(device: device)

        var config = RendererConfig()
        config.sampleCount = sampleCount
        config.strict = .off
        self.renderer = VRMRenderer(device: device, config: config)
        self.propRenderer = try PropSceneRenderer(device: device, sampleCount: sampleCount)
        self.pictureWorldRenderer = try PictureWorldRenderer(device: device, sampleCount: sampleCount)
        self.photographyPostProcessor = try PhotographyPostProcessor(device: device)
        self.manekiVFXRenderer = try ManekiVFXRenderer(device: device)

        super.init()

        applyLightingAndOutline()
        renderer.enableSpringBone = springBoneEnabled
        bindServiceCallbacks()
    }

    private func bindServiceCallbacks() {
        animationMixer.onMixerStateChanged = { [weak self] in self?.onVMCStatusChanged?() }
        animationMixer.vrmaPlayer.onStateChanged = { [weak self] in self?.onVMCStatusChanged?() }
        animationMixer.externalChannel.onStatusChanged = { [weak self] in self?.onVMCStatusChanged?() }
        animationMixer.externalChannel.onError = { [weak self] msg in
            self?.localMotionService.stop()
            self?.onVMCError?(msg)
        }
        animationMixer.ardyChannel.onStatusChanged = { [weak self] in self?.onVMCStatusChanged?() }
        animationMixer.audioFaceChannel.onStatusChanged = { [weak self] in self?.onVMCStatusChanged?() }
        localMotionService.onStateChanged = { [weak self] in self?.onVMCStatusChanged?() }
        localMotionService.onError = { [weak self] msg in self?.onVMCError?(msg) }
        localAudioFaceService.onStateChanged = { [weak self] in self?.onVMCStatusChanged?() }
        localAudioFaceService.onFinishedNaturally = { [weak self] in
            guard let self else { return }
            self.stopAudioFaceTest()
            self.onVMCStatusChanged?()
        }
        localAudioFaceService.onError = { [weak self] msg in
            self?.stopAudioFaceTest()
            self?.onVMCError?(msg)
        }
        localArdyService.onStateChanged = { [weak self] in self?.onVMCStatusChanged?() }
        localArdyService.onError = { [weak self] msg in
            self?.stopArdyMotionTest()
            self?.onVMCError?(msg)
        }
        sceneActionController.onPhaseChanged = { [weak self] in self?.onPictureWorldChanged?() }
        headParallaxTracker.onStateChanged = { [weak self] in
            self?.notifyUserInteraction()
            self?.onVMCStatusChanged?()
        }
        headParallaxTracker.onError = { [weak self] msg in
            self?.onVMCError?(msg)
        }
    }

    func loadModel(from url: URL, synchronousPhysics: Bool = false) async throws {
        if synchronousPhysics {
            renderer.config.synchronousSpringBone = true
        }
        let loaded = try await VRMModel.load(from: url, device: device)
        let profile = ModelProfile.resolve(forModelName: loaded.meta.name, fileURL: url)

        self.model = loaded
        self.loadedModelURL = url
        self.activeProfile = profile
        self.outfitNodeMeshes.removeAll()
        self.outfitState = OutfitState()

        poseController.captureRestPose(from: loaded)
        let outfitNodeSet = Set(profile.outfitNodeNames)
        for (idx, node) in loaded.nodes.enumerated() {
            if let name = node.name, outfitNodeSet.contains(name), let meshIdx = node.mesh {
                outfitNodeMeshes[name] = (idx, meshIdx)
            }
        }

        let (minBounds, maxBounds) = loaded.calculateBoundingBox()
        camera.fit(minBounds: minBounds, maxBounds: maxBounds)

        // Model-agnostic GPU floor-plane collider, auto flared-skirt detection, and profile-aware hand collider filter
        let colliderResult = AutoColliderBuilder.configure(
            model: loaded,
            profile: profile,
            minBounds: minBounds,
            maxBounds: maxBounds
        )

        // Propagate resolved skirt clearance scale to all VMC/AI ArmIK channels
        animationMixer.externalChannel.skirtClearanceScale = colliderResult.skirtClearanceScale
        animationMixer.ardyChannel.skirtClearanceScale = colliderResult.skirtClearanceScale
        animationMixer.audioFaceChannel.skirtClearanceScale = colliderResult.skirtClearanceScale

        renderer.loadModel(loaded)
        applyLightingAndOutline()
        expressionMixer.initializeForModel(loaded, renderer: renderer)
        recipeStore.loadRecipes(near: url, profile: profile)
        recipeStore.registerExpressions(on: loaded, controller: renderer.expressionController, profile: profile)
        poseController.loadAuthorAnimations(from: recipeStore.assetsFolderURL)

        if let folder = recipeStore.assetsFolderURL {
            await propRenderer.loadProps(from: folder)
        }
        syncPropRendererMode()

        applyAllBodyAndOutfitState(settlePhysics: true)
        renderer.enableSpringBone = springBoneEnabled

        if let view = hostView, view.drawableSize.width > 0, view.drawableSize.height > 0 {
            let aspect = Float(view.drawableSize.width / view.drawableSize.height)
            renderer.projectionMatrix = camera.projectionMatrix(aspect: aspect)
        } else {
            renderer.projectionMatrix = camera.projectionMatrix(aspect: 460.0 / 680.0)
        }
        renderer.viewMatrix = camera.viewMatrix

        AppLogger.shared.info("Model", "Loaded VRM '\(loaded.meta.name ?? url.lastPathComponent)' (profile=\(profile.id)) from \(url.path)")
        AppLogger.shared.info("Model", "PerfectSync=\(faceDriver.perfectSyncCapability), customExpressions=\(loaded.expressions?.custom.count ?? 0), outfitNodes=\(Array(outfitNodeMeshes.keys).sorted())")
        notifyUserInteraction()
    }

    // MARK: - Runtime Hot-Reload (⌘R / POST /reload)

    /// VRM file backing the current avatar (`nil` before the first model load).
    var currentModelURL: URL? { loadedModelURL }

    /// Best-effort display name used to re-resolve `profiles/*.json` `modelNameHints`.
    var currentModelDisplayName: String {
        model?.meta.name ?? loadedModelURL?.deletingPathExtension().lastPathComponent ?? activeProfile.displayName
    }

    /// Re-reads `profiles/*.json`, `animations.json` (author poses), expression recipes and clears
    /// the VFX material cache — pose/config/VFX tuning needs zero Swift recompiles.
    @discardableResult
    func reloadRuntimeConfigs() -> String {
        manekiVFXRenderer.clearEffectCache()

        guard let url = currentModelURL, let model = self.model else {
            AppLogger.shared.info("HotReload", "No VRM loaded — cleared VFX effect cache only")
            return "未加载模型：仅清空特效缓存"
        }

        let profile = ModelProfile.resolve(forModelName: model.meta.name, fileURL: url)
        activeProfile = profile

        // Re-show every known outfit node first, so an edited profile can re-map visibility from scratch.
        for entry in outfitNodeMeshes.values where entry.nodeIndex < model.nodes.count {
            model.nodes[entry.nodeIndex].mesh = entry.meshIndex
        }
        outfitNodeMeshes.removeAll()
        let outfitNodeSet = Set(profile.outfitNodeNames)
        for (idx, node) in model.nodes.enumerated() {
            if let name = node.name, outfitNodeSet.contains(name), let meshIdx = node.mesh {
                outfitNodeMeshes[name] = (idx, meshIdx)
            }
        }

        recipeStore.loadRecipes(near: url, profile: profile)
        poseController.animationPlayer.load(from: recipeStore.assetsFolderURL)
        recipeStore.registerExpressions(on: model, controller: renderer.expressionController, profile: profile)
        applyOutfitState()

        let clipCount = poseController.animationPlayer.bundle?.clips.count ?? 0
        let summary = "profile=\(profile.id), assets=\(recipeStore.assetsFolderURL?.lastPathComponent ?? "none"), expressions=\(recipeStore.availableFaceRecipes.count), clips=\(clipCount), vfxCache=cleared"
        AppLogger.shared.info("HotReload", "Reloaded runtime configs — \(summary)")
        notifyUserInteraction()
        return summary
    }

    // MARK: - Dynamic Frame Pacing

    func notifyUserInteraction(boostSeconds: TimeInterval = FramePacingPolicy.defaultInteractionBoostSeconds) {
        let now = CACurrentMediaTime()
        interactionBoostUntil = max(interactionBoostUntil, now + boostSeconds)
        updateFramePacing(now: now)
    }

    func updateFramePacing(now: TimeInterval = CACurrentMediaTime(), force: Bool = false) {
        guard let view = hostView else { return }
        let isVisible: Bool
        if let window = view.window {
            isVisible = window.isVisible
                && !window.isMiniaturized
                && window.occlusionState.contains(.visible)
        } else {
            isVisible = true
        }

        let signals = FramePacingSignals(
            isWindowVisible: isVisible,
            isLowPowerModeEnabled: ProcessInfo.processInfo.isLowPowerModeEnabled,
            hasActiveMotionStream: animationMixer.isAnyStreamReceiving
                || animationMixer.vrmaPlayer.isActive
                || animationMixer.isCrossfading
                || sceneActionController.isActivelyMoving
                || headParallaxTracker.hasFreshFace
                || cameraFocusController.isActive
                || manekiVFXRenderer.isActive
                || photographyPostProcessor.rimAuraLease.isActive,
            hasActiveGaussianRender: pictureWorldRenderer.gaussianRendererIfLoaded?.needsHighRefreshRate ?? false,
            hasRecentInteraction: now < interactionBoostUntil,
            isHeavyComputeActive: isCoreMLRoomBuilding
        )
        let decision = FramePacingPolicy.evaluate(mode: framePacingMode, signals: signals)
        guard force || decision != lastPacingDecision else { return }

        let wasPaused = view.isPaused
        if view.isPaused != decision.isPaused {
            view.isPaused = decision.isPaused
            if wasPaused && !decision.isPaused {
                // Reset delta timer on wake from occlusion so SpringBone/animation never sees a huge dt spike.
                lastFrameTime = now
            }
            AppLogger.shared.info("Perf", "Render loop \(decision.isPaused ? "paused (window occluded)" : "resumed (\(decision.preferredFPS) fps)")")
        }
        if !decision.isPaused && view.preferredFramesPerSecond != decision.preferredFPS {
            view.preferredFramesPerSecond = decision.preferredFPS
        }
        lastPacingDecision = decision
    }

    /// Convenience re-evaluation after an external state flip (e.g. Core ML room-build started/finished).
    func refreshFramePacing() {
        updateFramePacing(force: true)
    }

    // MARK: - Emotion → Audio2Face Live Sync

    private var lastSyncedAudioFaceEmotion: (AudioFaceEmotion, Double)?
    private var lastHousekeepingTime: TimeInterval = 0

    /// Mirrors the live emotion state onto Audio2Face-3D's native presets so ongoing speech immediately
    /// reflects LLM mood shifts instead of a stale lab-panel setting.
    func syncEmotionToAudioFaceIfNeeded(force: Bool = false) {
        guard localAudioFaceService.isRunning else {
            lastSyncedAudioFaceEmotion = nil
            return
        }
        let a2fPreset = emotionStateMachine.recommendedA2FEmotion
        let intensity = Double(emotionStateMachine.dominant.intensity)
        let mapped: AudioFaceEmotion
        switch a2fPreset {
        case "joy": mapped = .joy
        case "amusement": mapped = .cheekiness
        case "amazement": mapped = .amazement
        case "sadness": mapped = .sadness
        case "anger", "disgust": mapped = .anger
        case "fear": mapped = .sadness
        default: mapped = .neutral
        }
        let targetStrength: Double = (mapped == .neutral)
            ? 0.0
            : min(1.0, max(0.25, (intensity * 20.0).rounded() / 20.0))

        if !force, let last = lastSyncedAudioFaceEmotion, last == (mapped, targetStrength) { return }

        var nextParams = localAudioFaceService.params
        nextParams.emotion = mapped
        nextParams.emotionStrength = targetStrength
        localAudioFaceService.pushLiveParams(nextParams)
        lastSyncedAudioFaceEmotion = (mapped, targetStrength)
    }

    // MARK: - ~1s Periodic Housekeeping

    /// Cheap once-per-second maintenance (emotion sync + ARDY thermal backpressure), driven by the render loop.
    private func runPeriodicHousekeeping(now: TimeInterval) {
        guard now - lastHousekeepingTime >= 1.0 else { return }
        lastHousekeepingTime = now
        syncEmotionToAudioFaceIfNeeded()
        if localArdyService.isRunning {
            localArdyService.setThermalBackpressure(level: ProcessInfo.processInfo.thermalState)
        }
    }

    // MARK: - Pointer Interactions (Tactile & Procedural Life)

    func handleViewClick(at viewPoint: NSPoint, in view: NSView) {
        guard let model else { return }
        let viewProj = renderer.projectionMatrix * renderer.viewMatrix
        let interaction = tactileController.handleClick(
            viewPoint: viewPoint,
            viewSize: view.bounds.size,
            model: model,
            viewProj: viewProj,
            faceRecipeIDs: recipeStore.availableFaceRecipes.map(\.id)
        )
        if let interaction { applyTactileInteraction(interaction) }
    }

    func handleViewHover(at viewPoint: NSPoint, in view: NSView) {
        guard let model else { return }
        let viewProj = renderer.projectionMatrix * renderer.viewMatrix
        let interaction = tactileController.handleHover(
            viewPoint: viewPoint,
            viewSize: view.bounds.size,
            model: model,
            viewProj: viewProj,
            faceRecipeIDs: recipeStore.availableFaceRecipes.map(\.id)
        )
        if let interaction { applyTactileInteraction(interaction) }
    }

    func handleWindowDragged(dx: Float, dy: Float) {
        tactileController.recordWindowDrag(dx: dx, dy: dy)
    }

    private func applyTactileInteraction(_ interaction: TactileInteractionController.Interaction) {
        switch interaction.action {
        case .headPat:
            if let name = interaction.expressionName {
                applyExpression(named: name)
            } else {
                setPresetMood(.happy)
            }
            emotionStateMachine.applyImpulse(emotion: "affection", intensity: 0.40)
            manekiVFXRenderer.spawnRandomClickEffect(at: interaction.worldPoint, preferHearts: true)
        case .cheekPoke:
            if let name = interaction.expressionName { applyExpression(named: name) }
            manekiVFXRenderer.spawnRandomClickEffect(at: interaction.worldPoint, preferHearts: false)
        case .bodyTap:
            manekiVFXRenderer.spawnRandomClickEffect(at: interaction.worldPoint, preferHearts: false)
        }
    }

    // MARK: - MTKViewDelegate

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        guard size.width > 0, size.height > 0 else { return }
        let aspect = Float(size.width / size.height)
        renderer.projectionMatrix = camera.projectionMatrix(aspect: aspect)
    }

    func draw(in view: MTKView) {
        let frameStart = CACurrentMediaTime()
        guard let drawable = view.currentDrawable,
              let commandBuffer = commandQueue.makeCommandBuffer() else {
            return
        }

        let rawFrameDelta = frameStart - lastFrameTime
        let dt = max(0.0, min(rawFrameDelta, 0.1))
        lastFrameTime = frameStart
        emotionStateMachine.tick(dt: dt)
        manekiVFXRenderer.advance(dt: dt)
        photographyPostProcessor.advanceAura(dt: dt)
        if localArdyService.isRunning, let returnIdlePrompt = ardyLeaseController.tick(dt: dt) {
            AppLogger.shared.info("ARDY", "One-shot lease expired -> smoothly returning to ARDY Idle posture")
            localArdyService.sendLivePrompt(returnIdlePrompt)
        }
        let elapsed = Float(frameStart - startTime)

        // Apply optional ParaPeek-style webcam head-tracked 3D parallax
        let headOffset = headParallaxTracker.step(dt: dt)
        if pictureWorldRenderer.isActive {
            camera.parallaxYawOffset = 0
            camera.parallaxPitchOffset = 0
            if let gs = pictureWorldRenderer.gaussianRendererIfLoaded, gs.isActive {
                gs.headParallaxOffset = SIMD3<Float>(
                    headOffset.x * 0.24,
                    headOffset.y * 0.12,
                    headOffset.z * 0.14
                )
            }
        } else {
            camera.parallaxYawOffset = headOffset.x * 0.28
            camera.parallaxPitchOffset = -headOffset.y * 0.16
        }

        let aspect = (view.drawableSize.height > 0)
            ? Float(view.drawableSize.width / view.drawableSize.height)
            : Float(view.bounds.width / max(view.bounds.height, 1))

        // C8 Mode 2 soft focus: project the active anchor into image UV and ease the canvas window.
        if pictureWorldRenderer.isActive && cameraFocusController.isActive {
            let anchorWorld = cameraFocusController.activeLease?.anchor.resolveWorldPosition(
                model: model,
                fallbackRoot: pictureWorldRenderer.avatarWorldPosition
            )
            let targetUV = anchorWorld.flatMap { pictureWorldRenderer.projectWorldPointToImageUV($0) }
            if let next = cameraFocusController.step2DCanvasFocus(
                dt: dt,
                targetImageUV: targetUV,
                currentZoom: pictureWorldRenderer.canvasZoom,
                currentPanUV: pictureWorldRenderer.currentCanvasPanUV
            ) {
                pictureWorldRenderer.setCanvasFocus(zoom: next.zoom, panUV: next.panUV, viewportAspect: aspect)
            }
        }

        if let pwMats = pictureWorldRenderer.cameraMatrices(viewportAspect: aspect) {
            renderer.projectionMatrix = pwMats.projection
            renderer.viewMatrix = pwMats.view
        } else {
            renderer.projectionMatrix = camera.projectionMatrix(aspect: aspect)
            renderer.viewMatrix = camera.viewMatrix
        }

        let avatarWorldPos = pictureWorldRenderer.isActive ? pictureWorldRenderer.avatarWorldPosition : .zero
        let avatarWorldYaw = pictureWorldRenderer.isActive ? pictureWorldRenderer.avatarWorldYaw : 0.0
        if !pictureWorldRenderer.isActive && cameraFocusController.isActive {
            cameraFocusController.step(dt: dt, camera: &camera, model: model, fallbackRoot: avatarWorldPos)
            renderer.viewMatrix = camera.viewMatrix
        }
        let camPose = currentCameraPoseForLookAt()

        let animationStart = CACurrentMediaTime()
        if let model {
            animationMixer.evaluate(
                model: model,
                renderer: renderer,
                poseController: poseController,
                recipeStore: recipeStore,
                expressionMixer: expressionMixer,
                emotionStateMachine: emotionStateMachine,
                elapsed: elapsed,
                dt: dt,
                idleBreathingEnabled: idleBreathingEnabled,
                poseMode: poseMode,
                cameraEyeWorld: camPose.eye,
                cameraTargetWorld: camPose.target,
                avatarWorldPosition: avatarWorldPos,
                avatarWorldYaw: avatarWorldYaw,
                window: view.window
            )
            if pictureWorldRenderer.isActive {
                if animationMixer.activeBodySource == .ardy,
                   poseMode != .sit,
                   let rootXZ = animationMixer.ardyChannel.latestWorldRootXZ {
                    pictureWorldRenderer.applyARDYRootMotion(
                        worldRootXZ: rootXZ,
                        viewportAspect: aspect,
                        goalTargetXZ: sceneActionController.activeWalkGoalXZ
                    )
                } else {
                    pictureWorldRenderer.resetARDYRootTracking()
                }
                sceneActionController.tick(dt: dt, on: self, viewportAspect: aspect)
                applySeatedUprightPostureIfNeeded()
                applyPictureWorldRootTransform()
            }
            tactileController.applyProceduralLife(
                to: model,
                activeBodySource: animationMixer.activeBodySource,
                poseMode: poseMode,
                dt: dt
            )
            tactileController.applySpringBoneInertia(to: model, dt: dt)
            _ = refreshSceneState(aspect: aspect)
        }
        let currentTactileExpression = expressionMixer.activeCustomExpression
            ?? expressionMixer.activePresetMood?.rawValue
        let expired = tactileController.tickTempExpressionExpiry(dt: dt)
        if tactileController.ownsExpression(named: currentTactileExpression) {
            if expired {
                // Return cleanly to default resting face instead of sticking on EmotionStateMachine's `.happy`.
                setPresetMood(nil)
            } else if tactileController.isFadingTempExpression {
                let w = tactileController.tempExpressionWeight
                if let customName = expressionMixer.activeCustomExpression {
                    renderer.setExpression(customName, weight: w)
                } else if let preset = expressionMixer.activePresetMood {
                    renderer.expressionController?.setMood(preset, intensity: w)
                }
            }
        }
        let animationMs = (CACurrentMediaTime() - animationStart) * 1000.0

        let usePostProcess = photographyPostProcessor.isActive
        let activeDescriptor: MTLRenderPassDescriptor
        if usePostProcess,
           let offscreenDesc = photographyPostProcessor.makeOffscreenRenderPassDescriptor(
               width: max(1, Int(view.drawableSize.width)),
               height: max(1, Int(view.drawableSize.height)),
               sampleCount: view.sampleCount
           ) {
            activeDescriptor = offscreenDesc
        } else if let directDesc = view.currentRenderPassDescriptor {
            directDesc.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            activeDescriptor = directDesc
        } else {
            return
        }

        let sceneBgStart = CACurrentMediaTime()
        if pictureWorldRenderer.hasOpaqueBackground,
           let colorTex = activeDescriptor.colorAttachments[0].texture,
           let depthTex = activeDescriptor.depthAttachment.texture {
            pictureWorldRenderer.encodePrepass(
                commandBuffer: commandBuffer,
                colorTexture: colorTex,
                depthTexture: depthTex,
                viewportAspect: aspect
            )
            if usePostProcess {
                photographyPostProcessor.captureBackgroundDepth(commandBuffer: commandBuffer)
            }
            activeDescriptor.colorAttachments[0].loadAction = .load
            activeDescriptor.depthAttachment.loadAction = .load
        }
        let sceneBgMs = (CACurrentMediaTime() - sceneBgStart) * 1000.0

        let drawProps = propRenderer.hasActiveProps
        let drawVFX = manekiVFXRenderer.isActive
        if drawProps || drawVFX || usePostProcess {
            activeDescriptor.colorAttachments[0].storeAction = (activeDescriptor.colorAttachments[0].resolveTexture != nil)
                ? .storeAndMultisampleResolve
                : .store
            activeDescriptor.depthAttachment.storeAction = .store
        }

        let vrmDrawStart = CACurrentMediaTime()
        renderer.draw(in: view, commandBuffer: commandBuffer, renderPassDescriptor: activeDescriptor)

        if drawProps,
           let colorTex = activeDescriptor.colorAttachments[0].texture,
           let depthTex = activeDescriptor.depthAttachment.texture {
            propRenderer.drawProps(
                commandBuffer: commandBuffer,
                colorTexture: colorTex,
                resolveTexture: activeDescriptor.colorAttachments[0].resolveTexture,
                depthTexture: depthTex,
                viewProjection: renderer.projectionMatrix * renderer.viewMatrix,
                cameraPosition: camPose.eye,
                bookWorldMatrix: poseController.computeBookWorldMatrix(time: elapsed, profile: activeProfile),
                time: elapsed,
                lightingPreset: lightingPreset
            )
        }
        let vrmDrawMs = (CACurrentMediaTime() - vrmDrawStart) * 1000.0

        let vfxStart = CACurrentMediaTime()
        if drawVFX,
           let colorTex = activeDescriptor.colorAttachments[0].texture,
           let depthTex = activeDescriptor.depthAttachment.texture {
            manekiVFXRenderer.encode(
                commandBuffer: commandBuffer,
                colorTexture: colorTex,
                resolveTexture: activeDescriptor.colorAttachments[0].resolveTexture,
                depthTexture: depthTex,
                viewMatrix: renderer.viewMatrix,
                projectionMatrix: renderer.projectionMatrix,
                cameraWorldPos: camPose.eye,
                anchorWorldPos: avatarWorldPos,
                resolveAnchor: { [weak self] anchor in
                    anchor.resolveWorldPosition(model: self?.model, fallbackRoot: avatarWorldPos)
                }
            )
        }
        let vfxMs = (CACurrentMediaTime() - vfxStart) * 1000.0

        let postFxStart = CACurrentMediaTime()
        if usePostProcess {
            let finalDesc = MTLRenderPassDescriptor()
            finalDesc.colorAttachments[0].texture = drawable.texture
            finalDesc.colorAttachments[0].loadAction = .clear
            finalDesc.colorAttachments[0].storeAction = .store
            photographyPostProcessor.encodePostProcess(
                commandBuffer: commandBuffer,
                destinationDescriptor: finalDesc,
                context: makePhotographyFrameContext(elapsed: elapsed)
            )
        }
        let postFxMs = (CACurrentMediaTime() - postFxStart) * 1000.0

        commandBuffer.addCompletedHandler { [weak self] cb in
            let gpuStart = cb.gpuStartTime
            let gpuEnd = cb.gpuEndTime
            guard gpuEnd > gpuStart else { return }
            let durationMs = (gpuEnd - gpuStart) * 1000.0
            Task { @MainActor [weak self] in
                self?.performanceProfiler.recordGPUSample(durationMs: durationMs)
            }
        }
        commandBuffer.present(drawable)
        commandBuffer.commit()
        let totalEncodeMs = (CACurrentMediaTime() - frameStart) * 1000.0
        updateFramePacing(now: frameStart)
        runPeriodicHousekeeping(now: frameStart)

        var subprocessPIDs: [String: Int32] = [:]
        if localArdyActive, let pid = localArdyService.processIdentifier {
            subprocessPIDs["ARDY"] = pid
        }
        if localAudioFaceActive, let pid = localAudioFaceService.processIdentifier {
            subprocessPIDs["AudioFace"] = pid
        }
        if localMotionActive, let pid = localMotionService.processIdentifier {
            subprocessPIDs["MediaPipe"] = pid
        }
        performanceProfiler.recordFrame(
            frameDeltaMs: rawFrameDelta * 1000.0,
            animationMs: animationMs,
            sceneBgMs: sceneBgMs,
            vrmDrawMs: vrmDrawMs,
            vfxMs: vfxMs,
            postFxMs: postFxMs,
            totalEncodeMs: totalEncodeMs,
            pacingTier: lastPacingDecision?.tierLabel ?? framePacingMode.rawValue,
            subprocessPIDs: subprocessPIDs
        )
        performanceProfiler.maybeEmitPeriodicLog(
            pose: poseMode.rawValue,
            props: propRenderer.activePropMode.rawValue,
            motion: localMotionActive ? "local" : "off",
            vmc: vmcReceiving ? "rx" : (vmcActive ? "listen" : "off")
        )
    }

    func currentCameraPoseForLookAt() -> (eye: SIMD3<Float>, target: SIMD3<Float>, nearZ: Float, farZ: Float) {
        if let pwPose = pictureWorldRenderer.activeCameraPose() {
            return pwPose
        }
        return (camera.eyePosition, camera.target, 0.05, 50.0)
    }

    func makePhotographyFrameContext(elapsed: Float) -> PhotographyPostProcessor.FrameContext {
        let camPose = currentCameraPoseForLookAt()
        let headWorldPos: SIMD3<Float>
        if let model,
           let headIdx = model.humanoid?.getBoneNode(.head),
           headIdx < model.nodes.count {
            let col = model.nodes[headIdx].worldMatrix.columns.3
            headWorldPos = SIMD3<Float>(col.x, col.y, col.z)
        } else {
            let base = pictureWorldRenderer.isActive ? pictureWorldRenderer.avatarWorldPosition : .zero
            headWorldPos = base + SIMD3<Float>(0, 1.32, 0)
        }

        let focusDepth = max(0.30, simd_length(headWorldPos - camPose.eye))
        let closeUpFactor: Float
        let lowAngleFactor: Float

        if pictureWorldRenderer.isActive {
            // Canvas zoom (1.0 -> 2.4x) or close camera proximity increases shallow DoF & portrait flare
            let zoomFactor = min(max((pictureWorldRenderer.canvasZoom - 1.0) / 1.2, 0.0), 1.0)
            let proxFactor = min(max((2.6 - focusDepth) / 1.4, 0.0), 1.0)
            closeUpFactor = max(zoomFactor, proxFactor * 0.65)
            let viewDir = simd_normalize(camPose.target - camPose.eye)
            lowAngleFactor = min(max((viewDir.y + 0.04) / 0.35, 0.0), 1.0)
        } else {
            // Mode 1: zooming closer to face smoothly increases DoF & warm-gold optical flare
            let baseDist = max(camera.defaultDistance, 1.2)
            let ratio = camera.distance / baseDist
            closeUpFactor = min(max((0.88 - ratio) / 0.56, 0.0), 1.0)
            // Negative OrbitCamera pitch = camera sits lower looking UP at character
            lowAngleFactor = min(max((-camera.effectivePitch - 0.02) / 0.45, 0.0), 1.0)
        }

        let aura = photographyPostProcessor.rimAuraLease
        let auraStrength = aura.effectiveStrength
        return PhotographyPostProcessor.FrameContext(
            hasOpaqueBackground: pictureWorldRenderer.hasOpaqueBackground,
            nearZ: camPose.nearZ,
            farZ: camPose.farZ,
            focusDepthMeters: focusDepth,
            closeUpFactor: closeUpFactor,
            lowAngleFactor: lowAngleFactor,
            keyLightDir2D: simd_normalize(SIMD2<Float>(-0.62, -0.78)),
            elapsedTime: elapsed,
            modelAuraColorAndStrength: SIMD4<Float>(aura.color, auraStrength)
        )
    }
}

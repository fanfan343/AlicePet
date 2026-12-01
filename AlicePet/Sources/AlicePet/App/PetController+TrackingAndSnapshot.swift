import CoreGraphics
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import VRMMetalKit
import simd

extension PetController {
    // MARK: - Timers & VMC / Local Subprocess Drivers

    func startTimers() {
        expressionMixer.startAutoBlink(
            rendererProvider: { [weak self] in self?.renderer },
            isCameraActive: { [weak self] in self?.animationMixer.isEyeAndBlinkCaptured ?? false }
        )
    }

    @discardableResult
    func startVMC(port: UInt16 = VMCTrackingController.defaultPort) -> Bool {
        expressionMixer.prepareForTrackingStart(on: renderer)
        animationMixer.preferredFullBodySource = .externalVMC
        return animationMixer.externalChannel.start(port: port)
    }

    func stopVMC() {
        localMotionService.stop()
        let wasActive = animationMixer.externalChannel.isListening
        animationMixer.externalChannel.stop(renderer: renderer, expressionMixer: expressionMixer)
        if wasActive && !animationMixer.isFaceCaptured {
            expressionMixer.resetAfterTrackingStop(on: renderer)
        }
        if wasActive && !localArdyActive {
            applyAllBodyAndOutfitState(settlePhysics: false)
        }
    }

    @discardableResult
    func startLocalMotionCapture(port: UInt16 = VMCTrackingController.defaultPort) -> Bool {
        if headParallaxTracker.isRunning {
            headParallaxTracker.stop()
        }
        if !vmcActive || vmcController.port != port {
            guard startVMC(port: port) else { return false }
        } else {
            animationMixer.preferredFullBodySource = .externalVMC
        }
        let ok = localMotionService.start(port: vmcController.port)
        if !ok {
            stopVMC()
        }
        return ok
    }

    func stopLocalMotionCapture() {
        stopVMC()
    }

    @discardableResult
    func startHeadParallax() -> Bool {
        if localMotionService.isRunning {
            stopLocalMotionCapture()
        }
        return headParallaxTracker.start(cameraUniqueID: localMotionService.selectedCameraUniqueID)
    }

    func stopHeadParallax() {
        headParallaxTracker.stop()
        camera.parallaxYawOffset = 0
        camera.parallaxPitchOffset = 0
        pictureWorldRenderer.gaussianRendererIfLoaded?.headParallaxOffset = .zero
    }

    @discardableResult
    func startAudioFaceTest(audioURL: URL? = nil, maxSeconds: Double = 0) -> Bool {
        if !animationMixer.audioFaceChannel.isListening {
            guard animationMixer.audioFaceChannel.start(port: 0) else { return false }
        }
        guard let boundPort = animationMixer.audioFaceChannel.boundPort else { return false }
        if localAudioFaceService.params.engine == .a2fClaire {
            expressionMixer.prepareForTrackingStart(on: renderer)
        }
        let ok = localAudioFaceService.start(audioURL: audioURL, port: boundPort, maxSeconds: maxSeconds)
        if !ok {
            animationMixer.audioFaceChannel.stop(renderer: renderer, expressionMixer: expressionMixer)
        }
        return ok
    }

    func stopAudioFaceTest() {
        localAudioFaceService.stop()
        let wasListening = animationMixer.audioFaceChannel.isListening
        animationMixer.audioFaceChannel.stop(renderer: renderer, expressionMixer: expressionMixer)
        if wasListening && !animationMixer.isFaceCaptured {
            expressionMixer.resetAfterTrackingStop(on: renderer)
        }
    }

    @discardableResult
    func startArdyMotionTest() -> Bool {
        if !animationMixer.ardyChannel.isListening {
            guard animationMixer.ardyChannel.start(port: 0) else { return false }
        }
        guard let boundPort = animationMixer.ardyChannel.boundPort else { return false }
        animationMixer.preferredFullBodySource = .ardy
        let ok = localArdyService.start(port: boundPort)
        if !ok {
            animationMixer.ardyChannel.stop()
        }
        return ok
    }

    func stopArdyMotionTest() {
        ardyLeaseController.reset()
        localArdyService.stop()
        animationMixer.ardyChannel.stop()
    }

    @discardableResult
    func performArdyAction(prompt: String, duration: TimeInterval = 3.5, cfg: Double? = nil) -> Bool {
        let resolved = ardyLeaseController.performAction(prompt, duration: duration)
        if localArdyActive {
            localArdyService.sendLivePrompt(resolved, cfg: cfg)
            return true
        }
        localArdyService.currentPrompt = resolved
        if let cfg { localArdyService.cfgWeight = cfg }
        return startArdyMotionTest()
    }

    @discardableResult
    func setArdyPosture(prompt: String, cfg: Double? = nil) -> Bool {
        let resolved = ardyLeaseController.setPosture(prompt)
        if localArdyActive {
            localArdyService.sendLivePrompt(resolved, cfg: cfg)
            return true
        }
        localArdyService.currentPrompt = resolved
        if let cfg { localArdyService.cfgWeight = cfg }
        return startArdyMotionTest()
    }

    func focusCamera(anchor: BodyBoneAnchor, distance: Float? = nil, ttl: TimeInterval? = 5.0) {
        if anchor == .world && distance == nil {
            cameraFocusController.releaseToSaved()
        } else {
            cameraFocusController.focus(anchor: anchor, distance: distance, ttl: ttl, currentCamera: camera)
        }
        notifyUserInteraction()
    }

    func triggerModelRimAura(colorName: String, intensity: Float = 0.85, ttl: Float = 4.0) {
        let rgb = ModelRimAuraLease.colorFromName(colorName)
        photographyPostProcessor.rimAuraLease.trigger(color: rgb, intensity: intensity, ttl: ttl)
        notifyUserInteraction()
    }

    func clearInteractiveEffectsAndFocus() {
        manekiVFXRenderer.clear()
        photographyPostProcessor.rimAuraLease.clear()
        cameraFocusController.releaseToSaved()
        notifyUserInteraction()
    }

    /// One-click feasibility showcase simulating future LLM multimodal orchestration:
    /// 1 = Hand gift VFX on rightHand + C8 camera focus to hand + ARDY One-Shot wave (auto-returns to ARDY Idle)
    /// 2 = ARDY One-Shot happy spin + V1 full-body sakura silhouette rim aura
    /// 3 = Composite: C8 close-up face focus + rightHand gift + soft cyan rim aura + gentle ARDY gesture
    func runInteractiveFeasibilityDemo(_ demoId: Int) {
        switch demoId {
        case 1:
            if let giftURL = ManekiVFXRenderer.resolveEffectURL(named: "hand_gift_3d") {
                _ = try? manekiVFXRenderer.spawnEffect(from: giftURL, anchor: .rightHand, ttl: 5.5, scale: 1.0, replaceExisting: true)
            }
            focusCamera(anchor: .rightHand, distance: 0.95, ttl: 4.8)
            _ = performArdyAction(
                prompt: "a petite gentle young girl holds up her right hand to show a small glowing gift happily",
                duration: 4.0
            )
            AppLogger.shared.info("Demo", "Started Feasibility Demo 1: Hand Gift VFX (rightHand) + C8 Camera Focus + ARDY One-Shot")
        case 2:
            triggerModelRimAura(colorName: "sakura", intensity: 0.95, ttl: 4.5)
            _ = performArdyAction(
                prompt: "a petite gentle young girl spins around once happily showing her outfit gracefully",
                duration: 3.5
            )
            AppLogger.shared.info("Demo", "Started Feasibility Demo 2: ARDY One-Shot Spin (auto-return ARDY Idle) + Model Rim Aura")
        case 3:
            if let giftURL = ManekiVFXRenderer.resolveEffectURL(named: "hand_gift_3d") {
                _ = try? manekiVFXRenderer.spawnEffect(from: giftURL, anchor: .rightHand, ttl: 6.0, scale: 0.85, replaceExisting: false)
            }
            triggerModelRimAura(colorName: "cyan", intensity: 0.72, ttl: 6.0)
            focusCamera(anchor: .head, distance: 0.82, ttl: 5.5)
            _ = performArdyAction(
                prompt: "a petite gentle young girl leans slightly forward and waves softly while talking warmly",
                duration: 4.5
            )
            AppLogger.shared.info("Demo", "Started Feasibility Demo 3: Composite Face Focus + Hand Gift + Rim Aura + ARDY")
        default:
            clearInteractiveEffectsAndFocus()
        }
    }

    var isVRMAActive: Bool { animationMixer.vrmaPlayer.isActive }
    var activeVRMAName: String? { animationMixer.vrmaPlayer.activeClipName }

    @discardableResult
    func playVRMA(from url: URL, loop: Bool = false, speed: Float = 1.0) throws -> Bool {
        guard let model else {
            throw NSError(domain: "AlicePet.VRMA", code: 1, userInfo: [NSLocalizedDescriptionKey: "No VRM model loaded"])
        }
        animationMixer.preferredFullBodySource = .vrma
        try animationMixer.vrmaPlayer.loadAndPlay(url: url, model: model, loop: loop, speed: speed)
        return true
    }

    func stopVRMA() {
        animationMixer.vrmaPlayer.stop(expressionMixer: expressionMixer, renderer: renderer)
        if animationMixer.preferredFullBodySource == .vrma {
            animationMixer.preferredFullBodySource = nil
        }
    }

    func stopAllTrackingSync() {
        headParallaxTracker.stop()
        localMotionService.stopSync()
        localAudioFaceService.stopSync()
        localArdyService.stopSync()
        animationMixer.stopAllChannels()
    }

    // MARK: - Offscreen Snapshot (CLI verification)

    func renderSnapshot(
        to outputURL: URL,
        width: Int = 720,
        height: Int = 1024,
        animTime: Float = 0.8,
        applyBaseState: Bool = true
    ) async throws {
        if applyBaseState {
            applyAllBodyAndOutfitState(settlePhysics: true, animTime: animTime)
        }
        if pictureWorldRenderer.isActive {
            applyPictureWorldRootTransform()
        }

        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        depthDesc.usage = [.renderTarget]
        depthDesc.storageMode = .shared

        guard let colorTex = device.makeTexture(descriptor: colorDesc),
              let depthTex = device.makeTexture(descriptor: depthDesc) else {
            throw NSError(domain: "AlicePet", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate offscreen textures"])
        }

        let hasOpaqueBG = pictureWorldRenderer.hasOpaqueBackground
        let usePostProcess = photographyPostProcessor.isActive
        let drawVFX = manekiVFXRenderer.isActive
        let aspect = Float(width) / Float(height)

        let renderColorTex: MTLTexture
        let renderDepthTex: MTLTexture
        let rpd: MTLRenderPassDescriptor
        if usePostProcess,
           let offDesc = photographyPostProcessor.makeOffscreenRenderPassDescriptor(width: width, height: height, sampleCount: 1),
           let offColor = offDesc.colorAttachments[0].texture,
           let offDepth = offDesc.depthAttachment.texture {
            renderColorTex = offColor
            renderDepthTex = offDepth
            rpd = offDesc
            rpd.colorAttachments[0].loadAction = hasOpaqueBG ? .load : .clear
            rpd.depthAttachment.loadAction = hasOpaqueBG ? .load : .clear
            rpd.colorAttachments[0].storeAction = .store
            rpd.depthAttachment.storeAction = .store
        } else {
            renderColorTex = colorTex
            renderDepthTex = depthTex
            let directRPD = MTLRenderPassDescriptor()
            directRPD.colorAttachments[0].texture = colorTex
            directRPD.colorAttachments[0].loadAction = hasOpaqueBG ? .load : .clear
            directRPD.colorAttachments[0].storeAction = .store
            directRPD.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            directRPD.depthAttachment.texture = depthTex
            directRPD.depthAttachment.loadAction = hasOpaqueBG ? .load : .clear
            directRPD.depthAttachment.storeAction = (propRenderer.hasActiveProps || drawVFX) ? .store : .dontCare
            directRPD.depthAttachment.clearDepth = 1.0
            rpd = directRPD
        }

        if let pwMats = pictureWorldRenderer.cameraMatrices(viewportAspect: aspect) {
            renderer.projectionMatrix = pwMats.projection
            renderer.viewMatrix = pwMats.view
        } else {
            renderer.projectionMatrix = camera.projectionMatrix(aspect: aspect)
            renderer.viewMatrix = camera.viewMatrix
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw NSError(domain: "AlicePet", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to create command buffer"])
        }

        if hasOpaqueBG {
            pictureWorldRenderer.encodePrepass(
                commandBuffer: commandBuffer,
                colorTexture: renderColorTex,
                depthTexture: renderDepthTex,
                viewportAspect: aspect,
                synchronousGaussian: true
            )
            if usePostProcess {
                photographyPostProcessor.captureBackgroundDepth(commandBuffer: commandBuffer)
            }
        }

        renderer.drawOffscreenHeadless(
            to: renderColorTex,
            depth: renderDepthTex,
            commandBuffer: commandBuffer,
            renderPassDescriptor: rpd
        )

        if propRenderer.hasActiveProps {
            propRenderer.drawProps(
                commandBuffer: commandBuffer,
                colorTexture: renderColorTex,
                resolveTexture: nil,
                depthTexture: renderDepthTex,
                viewProjection: renderer.projectionMatrix * renderer.viewMatrix,
                cameraPosition: currentCameraPoseForLookAt().eye,
                bookWorldMatrix: poseController.computeBookWorldMatrix(time: animTime, profile: activeProfile),
                time: animTime,
                lightingPreset: lightingPreset
            )
        }

        if drawVFX {
            let anchorPos = pictureWorldRenderer.isActive ? pictureWorldRenderer.avatarWorldPosition : .zero
            manekiVFXRenderer.encode(
                commandBuffer: commandBuffer,
                colorTexture: renderColorTex,
                resolveTexture: nil,
                depthTexture: renderDepthTex,
                viewMatrix: renderer.viewMatrix,
                projectionMatrix: renderer.projectionMatrix,
                cameraWorldPos: currentCameraPoseForLookAt().eye,
                anchorWorldPos: anchorPos,
                resolveAnchor: { [weak self] anchor in
                    anchor.resolveWorldPosition(model: self?.model, fallbackRoot: anchorPos)
                }
            )
        }

        if usePostProcess {
            let finalDesc = MTLRenderPassDescriptor()
            finalDesc.colorAttachments[0].texture = colorTex
            finalDesc.colorAttachments[0].loadAction = .clear
            finalDesc.colorAttachments[0].storeAction = .store
            photographyPostProcessor.encodePostProcess(
                commandBuffer: commandBuffer,
                destinationDescriptor: finalDesc,
                context: makePhotographyFrameContext(elapsed: animTime)
            )
        }

        await withCheckedContinuation { continuation in
            commandBuffer.addCompletedHandler { _ in
                continuation.resume()
            }
            commandBuffer.commit()
        }

        try exportBGRA8Texture(colorTex, to: outputURL)
    }

    private func exportBGRA8Texture(_ texture: MTLTexture, to url: URL) throws {
        let width = texture.width
        let height = texture.height
        let bytesPerRow = width * 4
        var data = Data(count: bytesPerRow * height)
        data.withUnsafeMutableBytes { buf in
            guard let ptr = buf.baseAddress else { return }
            texture.getBytes(ptr, bytesPerRow: bytesPerRow, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        }
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw NSError(domain: "AlicePet", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed to create CGDataProvider"])
        }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        guard let image = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: bytesPerRow,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ) else {
            throw NSError(domain: "AlicePet", code: 5, userInfo: [NSLocalizedDescriptionKey: "Failed to create CGImage"])
        }
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw NSError(domain: "AlicePet", code: 6, userInfo: [NSLocalizedDescriptionKey: "Failed to create image destination"])
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else {
            throw NSError(domain: "AlicePet", code: 7, userInfo: [NSLocalizedDescriptionKey: "Failed to write PNG"])
        }
    }
}

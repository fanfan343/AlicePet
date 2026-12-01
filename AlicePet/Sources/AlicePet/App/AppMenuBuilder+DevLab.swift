import AppKit

extension AppDelegate {
    // MARK: - 高级与实验室 (折叠收口所有实验/AI驱动/调试能力)

    func buildDevAndLabRootItem() -> NSMenuItem {
        let labMenu = NSMenu()

        // Motion & Face Capture (MediaPipe / External VMC)
        labMenu.addItem(buildCaptureSubmenuItem())
        labMenu.addItem(.separator())

        // AI Motion & Audio2Face Lab panels
        let openArdyItem = makeToggleItem(
            controller.localArdyActive ? "文本驱动动作 (ARDY Mini · 运行中)…" : "文本驱动动作 (ARDY Mini)…",
            action: #selector(openLabArdyPanel),
            isOn: controller.localArdyActive
        )
        labMenu.addItem(openArdyItem)

        labMenu.addItem(makeToggleItem(
            "性能监测器 (CPU / GPU / 显存)…",
            action: #selector(togglePerformanceMonitorPanel),
            isOn: performanceMonitorPanel?.isVisible ?? false
        ))

        // One-click ARDY × Model-Interactive VFX × C8 Camera Focus feasibility showcase
        let demoMenu = NSMenu()
        let demoChoices: [(String, Int)] = [
            ("演示 1：右手星光礼球 + 镜头聚焦右手 + ARDY 展示（自动回 Idle）", 1),
            ("演示 2：ARDY 开心转圈（短时租约自动回 Idle）+ 全身樱粉边缘光", 2),
            ("演示 3：复合演出（镜头拉近脸部 + 右手礼球 + 冰蓝边缘光 + ARDY）", 3),
            ("清除所有测试特效与镜头引导", 0),
        ]
        for (title, tag) in demoChoices {
            if tag == 0 { demoMenu.addItem(.separator()) }
            let item = NSMenuItem(title: title, action: #selector(triggerInteractiveFeasibilityDemo(_:)), keyEquivalent: "")
            item.target = self
            item.tag = tag
            demoMenu.addItem(item)
        }
        labMenu.addItem(makeSubmenuRoot("多模态交互测试 (ARDY × VFX × 镜头)", submenu: demoMenu))

        let audioMenu = NSMenu()
        let audioTestTitle = controller.localAudioFaceActive
            ? "停止音频口型测试（\(controller.localAudioFaceService.activeAudioName ?? "播放中")）"
            : "播放示例音频口型测试"
        audioMenu.addItem(makeToggleItem(audioTestTitle, action: #selector(toggleLabAudioFaceTest), isOn: controller.localAudioFaceActive))

        let customAudioItem = NSMenuItem(title: "选择音频文件测试…", action: #selector(pickCustomAudioForLabTest), keyEquivalent: "")
        customAudioItem.target = self
        audioMenu.addItem(customAudioItem)

        let openTuningItem = NSMenuItem(title: "口型与表情调参面板…", action: #selector(openLabLipSyncTuningPanel), keyEquivalent: "")
        openTuningItem.target = self
        audioMenu.addItem(openTuningItem)
        labMenu.addItem(makeSubmenuRoot("音频口型测试 (Audio2Face)", submenu: audioMenu))

        // Optional Python DepthPro2-B room builder (when user explicitly wants B-tier PyTorch quality)
        let pyRoomItem = NSMenuItem(
            title: sceneBuildInProgress ? "正在建房…" : "使用 Python 后端建房 (DepthPro2-B)…",
            action: #selector(createPictureWorldFromImage),
            keyEquivalent: ""
        )
        pyRoomItem.target = self
        pyRoomItem.isEnabled = !sceneBuildInProgress
        labMenu.addItem(pyRoomItem)

        // Optional manual prop override (only if this model has loaded props)
        if controller.recipeStore.assetsFolderURL != nil {
            let propMenu = NSMenu()
            let autoPropItem = NSMenuItem(title: "随姿态自动", action: #selector(selectPropOverride(_:)), keyEquivalent: "")
            autoPropItem.target = self
            autoPropItem.representedObject = "__auto__"
            autoPropItem.state = (controller.manualPropOverride == nil) ? .on : .off
            propMenu.addItem(autoPropItem)

            let propChoices: [(String, PropSceneRenderer.ActivePropMode)] = [
                ("魔法书", .bookOnly),
                ("下午茶套装", .teaSetOnly),
                ("全部显示", .bookAndTea),
                ("全部隐藏", .none),
            ]
            for (title, mode) in propChoices {
                let item = NSMenuItem(title: title, action: #selector(selectPropOverride(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = mode.rawValue
                item.state = (controller.manualPropOverride == mode) ? .on : .off
                propMenu.addItem(item)
            }
            labMenu.addItem(makeSubmenuRoot("道具手动覆盖", submenu: propMenu))
        }

        labMenu.addItem(.separator())

        let mixerStatus = "动画混合：\(controller.animationMixer.activeBodySource.displayLabel) / \(controller.animationMixer.activeFaceSource.rawValue)"
        let labInfoItem = NSMenuItem(title: mixerStatus, action: nil, keyEquivalent: "")
        labInfoItem.isEnabled = false
        labMenu.addItem(labInfoItem)

        let emo = controller.emotionStateMachine.snapshot()
        let ctrlStatus = controlServer.isRunning
            ? "Agent 控制桥：127.0.0.1:\(controlServer.port) · \(emo.dominantEmotion)(\(String(format: "%.2f", emo.dominantIntensity)))"
            : "Agent 控制桥：未启动"
        let ctrlInfoItem = NSMenuItem(title: ctrlStatus, action: nil, keyEquivalent: "")
        ctrlInfoItem.isEnabled = false
        labMenu.addItem(ctrlInfoItem)

        let logItem = NSMenuItem(title: "打开运行日志文件夹", action: #selector(openLogFolder), keyEquivalent: "l")
        logItem.target = self
        labMenu.addItem(logItem)

        let anyDevRunning = controller.localAudioFaceActive
            || controller.localArdyActive
            || controller.localMotionActive
            || controller.vmcActive
        return makeSubmenuRoot(anyDevRunning ? "高级与实验室（运行中）" : "高级与实验室", submenu: labMenu)
    }

    private func buildCaptureSubmenuItem() -> NSMenuItem {
        let captureMenu = NSMenu()
        let vmcPort = controller.vmcActive ? controller.vmcController.port : preferredVMCPort

        let localToggleTitle = controller.localMotionActive
            ? "关闭摄像头动捕（释放摄像头）"
            : "开启摄像头动捕 (MediaPipe)"
        captureMenu.addItem(makeToggleItem(localToggleTitle, action: #selector(toggleLocalMotionCapture), isOn: controller.localMotionActive))
        captureMenu.addItem(makeToggleItem("联动上半身与双臂", action: #selector(toggleLocalMotionBody), isOn: controller.localMotionService.enableBody))
        captureMenu.addItem(makeToggleItem("联动双手与十指", action: #selector(toggleLocalMotionHands), isOn: controller.localMotionService.enableHands))
        captureMenu.addItem(makeToggleItem("镜像左右动作", action: #selector(toggleLocalMotionMirror), isOn: controller.localMotionService.mirrorMode))

        let deviceMenu = NSMenu()
        let cameras = LocalMotionService.availableCameras()
        let resolvedIdx = controller.localMotionService.resolvedCameraIndex()
        if cameras.isEmpty {
            let emptyItem = NSMenuItem(title: "未检测到摄像头（默认索引 0）", action: nil, keyEquivalent: "")
            emptyItem.isEnabled = false
            deviceMenu.addItem(emptyItem)
        } else {
            for cam in cameras {
                let item = NSMenuItem(title: "[\(cam.index)] \(cam.displayTitle)", action: #selector(selectLocalMotionCamera(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = cam.uniqueID
                item.state = (resolvedIdx == cam.index) ? .on : .off
                deviceMenu.addItem(item)
            }
        }
        deviceMenu.addItem(.separator())
        for tier in MotionPoseModelTier.allCases {
            let item = NSMenuItem(title: tier.displayTitle, action: #selector(selectLocalMotionPoseTier(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = tier.rawValue
            item.state = (controller.localMotionService.poseModel == tier) ? .on : .off
            deviceMenu.addItem(item)
        }
        captureMenu.addItem(makeSubmenuRoot("摄像头与精度", submenu: deviceMenu))

        captureMenu.addItem(.separator())

        let extActive = controller.vmcActive && !controller.localMotionActive
        let extVMCTitle = extActive
            ? "关闭外部 VMC 接收 (UDP \(vmcPort))"
            : "开启外部 VMC 接收 (UDP \(vmcPort))"
        captureMenu.addItem(makeToggleItem(extVMCTitle, action: #selector(toggleExternalVMCReceiver), isOn: extActive))

        let vmcStatusText: String
        if !controller.vmcActive {
            vmcStatusText = "状态：未开启"
        } else if controller.vmcReceiving {
            let modeTag = controller.localMotionActive ? "本机精捕" : "外部 VMC"
            vmcStatusText = "状态：\(modeTag)接收中（\(controller.vmcController.receivedBoneCount) 骨 / \(controller.vmcController.receivedBlendShapeCount) 表情）"
        } else if controller.localMotionActive {
            vmcStatusText = "状态：摄像头模型加载中…"
        } else {
            vmcStatusText = "状态：监听 UDP \(vmcPort)，等待发包…"
        }
        let vmcStatusItem = NSMenuItem(title: vmcStatusText, action: nil, keyEquivalent: "")
        vmcStatusItem.isEnabled = false
        captureMenu.addItem(vmcStatusItem)

        let localIP = VMCTrackingController.primaryLocalIPv4() ?? "127.0.0.1"
        let copyIPItem = NSMenuItem(
            title: "复制本机地址：\(localIP):\(vmcPort)",
            action: #selector(copyLocalVMCAddress(_:)),
            keyEquivalent: ""
        )
        copyIPItem.target = self
        copyIPItem.representedObject = localIP
        captureMenu.addItem(copyIPItem)

        let portMenu = NSMenu()
        let portChoices: [(String, UInt16)] = [
            ("39539（默认 · Waidayo / XR Animator）", VMCTrackingController.defaultPort),
            ("39540（备用端口）", VMCTrackingController.secondaryPort),
        ]
        for (title, portNum) in portChoices {
            let item = NSMenuItem(title: title, action: #selector(selectVMCPort(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = Int(portNum)
            item.state = (vmcPort == portNum) ? .on : .off
            portMenu.addItem(item)
        }
        captureMenu.addItem(makeSubmenuRoot("监听端口（\(vmcPort)）", submenu: portMenu))
        captureMenu.addItem(makeToggleItem(
            "应用 Hips 根位移",
            action: #selector(toggleVMCAppliesHipsPosition),
            isOn: controller.vmcController.appliesHipsPosition
        ))

        let rootTitle: String
        if controller.localMotionActive {
            rootTitle = controller.vmcReceiving ? "摄像头与外部动捕（运行中）" : "摄像头与外部动捕（启动中…）"
        } else if controller.vmcReceiving {
            rootTitle = "摄像头与外部动捕（VMC 接收中）"
        } else if controller.vmcActive {
            rootTitle = "摄像头与外部动捕（监听中）"
        } else {
            rootTitle = "摄像头与外部动捕"
        }
        return makeSubmenuRoot(rootTitle, submenu: captureMenu)
    }
}

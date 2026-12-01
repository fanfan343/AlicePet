import AppKit
import VRMMetalKit

extension AppDelegate {
    /// Clean 4-group macOS native menu + collapsible Advanced/Lab drawer:
    /// 1. 空间与房间  2. 角色与外观  3. 动作与表情  4. 窗口与交互  + 高级与实验室
    func buildMenu() -> NSMenu {
        let menu = NSMenu()

        let modelName = controller.model?.meta.name ?? controller.activeProfile.displayName
        let modeLabel: String
        if controller.isPictureWorldActive {
            let room = controller.pictureWorldRenderer.config?.name ?? "房间"
            let gsSuffix = controller.pictureWorldRenderer.hasActiveGaussianSplat ? " · 3DGS" : ""
            modeLabel = "画中世界 · \(room)\(gsSuffix)"
        } else {
            modeLabel = "桌宠模式"
        }
        let headerItem = NSMenuItem(title: "\(modelName) · \(modeLabel)", action: nil, keyEquivalent: "")
        headerItem.isEnabled = false
        menu.addItem(headerItem)
        menu.addItem(.separator())

        // 4 daily functional groups
        menu.addItem(buildSpaceAndRoomRootItem())
        menu.addItem(buildCharacterAndLookRootItem())
        menu.addItem(buildActionAndExpressionRootItem())
        menu.addItem(buildWindowAndInteractionRootItem())

        menu.addItem(.separator())

        // Top-2 most frequent desktop toggles directly at root level
        menu.addItem(makeToggleItem("窗口置顶", action: #selector(toggleAlwaysOnTop), isOn: isAlwaysOnTop))
        menu.addItem(makeToggleItem("鼠标穿透", action: #selector(toggleClickThrough), isOn: isClickThrough))

        menu.addItem(.separator())

        // Zero-recompile runtime tuning: profiles/*.json, animations.json & vfx/*.vfx.json
        let reloadItem = NSMenuItem(
            title: "热重载配置与特效",
            action: #selector(reloadRuntimeConfigsAction),
            keyEquivalent: "r"
        )
        reloadItem.target = self
        menu.addItem(reloadItem)

        menu.addItem(.separator())

        // Collapsible advanced / experimental / AI driver tools
        menu.addItem(buildDevAndLabRootItem())

        menu.addItem(.separator())

        let quitItem = NSMenuItem(title: "退出 AlicePet", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        return menu
    }

    // MARK: - 1. 空间与房间

    private func buildSpaceAndRoomRootItem() -> NSMenuItem {
        let menu = NSMenu()

        if controller.isPictureWorldActive {
            let exitItem = NSMenuItem(title: "返回桌宠模式", action: #selector(exitPictureWorldMode), keyEquivalent: "")
            exitItem.target = self
            menu.addItem(exitItem)
            menu.addItem(.separator())
        }

        let createTitle = sceneBuildInProgress ? "正在从图片创建房间…" : "从图片创建房间…"
        let createItem = NSMenuItem(title: createTitle, action: #selector(createPictureWorldFromImageSmart), keyEquivalent: "")
        createItem.target = self
        createItem.isEnabled = !sceneBuildInProgress
        menu.addItem(createItem)

        // Room switcher submenu
        let switchMenu = NSMenu()
        let discoveredScenes = discoverPictureWorldScenes()
        for folder in discoveredScenes {
            let item = NSMenuItem(
                title: folder.lastPathComponent,
                action: #selector(selectPictureWorldScene(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.representedObject = folder.path
            item.state = (controller.pictureWorldRenderer.sceneFolderURL?.standardizedFileURL == folder.standardizedFileURL) ? .on : .off
            switchMenu.addItem(item)
        }
        if !discoveredScenes.isEmpty {
            switchMenu.addItem(.separator())
        }
        switchMenu.addItem(makeToggleItem(
            "空透明舞台（零场景显存）",
            action: #selector(enterEmptyTransparentPictureWorld),
            isOn: controller.pictureWorldRenderer.isEmptyTransparentMode
        ))
        let openDirItem = NSMenuItem(title: "打开自定义房间目录…", action: #selector(pickPictureWorldScene), keyEquivalent: "")
        openDirItem.target = self
        switchMenu.addItem(openDirItem)
        menu.addItem(makeSubmenuRoot("切换房间", submenu: switchMenu))

        // ParaPeek-style Apple Vision webcam head-tracked 3D parallax (works in both Mode 1 & 3DGS Mode 2)
        menu.addItem(.separator())
        menu.addItem(makeToggleItem(
            controller.headParallaxActive ? "摄像头裸眼 3D 视差（运行中）" : "摄像头裸眼 3D 视差（跟随人脸）",
            action: #selector(toggleHeadTrackedParallax),
            isOn: controller.headParallaxActive
        ))
        if controller.headParallaxActive {
            let recenterItem = NSMenuItem(title: "重新校准正中坐姿", action: #selector(recenterHeadTrackedParallax), keyEquivalent: "")
            recenterItem.target = self
            menu.addItem(recenterItem)
        }

        // JSON-to-MSL ManekiVFX effects (auto-discovered from vfx/*.vfx.json)
        let vfxFiles = ManekiVFXRenderer.discoverEffects()
        if !vfxFiles.isEmpty {
            let vfxMenu = NSMenu()
            let offItem = NSMenuItem(title: "关闭特效", action: #selector(selectManekiVFX(_:)), keyEquivalent: "")
            offItem.target = self
            offItem.representedObject = ""
            offItem.state = controller.manekiVFXRenderer.isActive ? .off : .on
            vfxMenu.addItem(offItem)
            vfxMenu.addItem(.separator())
            for url in vfxFiles {
                let name = url.lastPathComponent.replacingOccurrences(of: ".vfx.json", with: "")
                let item = NSMenuItem(title: name, action: #selector(selectManekiVFX(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = url.path
                item.state = (controller.manekiVFXRenderer.activeEffectURL?.path == url.path) ? .on : .off
                vfxMenu.addItem(item)
            }
            let vfxTitle = controller.manekiVFXRenderer.isActive
                ? "空间特效 (\(controller.manekiVFXRenderer.activeEffectName ?? "运行中"))"
                : "空间特效 (VFX)"
            menu.addItem(makeSubmenuRoot(vfxTitle, submenu: vfxMenu))
        }

        // Context-aware room controls (3DGS parallax & seat anchors)
        if controller.isPictureWorldActive && !controller.pictureWorldRenderer.isEmptyTransparentMode {
            menu.addItem(.separator())
            if let gs = controller.pictureWorldRenderer.gaussianRendererIfLoaded,
               gs.hasLoadedSplats || gs.isLoading {
                let gsTitle = gs.isLoading
                    ? "正在加载 3D 高斯视差…"
                    : "3D 高斯立体视差（右键微拖）"
                let gsItem = makeToggleItem(gsTitle, action: #selector(toggleGaussianParallaxMode), isOn: gs.isEnabled && gs.hasLoadedSplats)
                gsItem.isEnabled = !gs.isLoading
                menu.addItem(gsItem)
            } else {
                let attachGS = NSMenuItem(title: "加载 3D 高斯视差 (.ply / .spz)…", action: #selector(attachGaussianSplatToScene), keyEquivalent: "")
                attachGS.target = self
                menu.addItem(attachGS)
            }

            if let anchors = controller.pictureWorldRenderer.config?.anchors {
                let seats = anchors.filter { $0.kind == "seat" }
                if !seats.isEmpty {
                    let seatMenu = NSMenu()
                    for anchor in seats {
                        let isSeatedHere = (controller.sceneActionController.seatedAnchor?.id == anchor.id)
                        let isWalkingHere = (controller.sceneActionController.activeTaskIdentifier == "walking_to:\(anchor.id)")
                        let title = isSeatedHere ? "\(anchor.label)（已就座）" : (isWalkingHere ? "\(anchor.label)（前往中…）" : anchor.label)
                        let seatItem = NSMenuItem(title: title, action: #selector(walkToSceneSeat(_:)), keyEquivalent: "")
                        seatItem.target = self
                        seatItem.representedObject = anchor.id
                        seatItem.state = (isSeatedHere || isWalkingHere) ? .on : .off
                        seatMenu.addItem(seatItem)
                    }
                    menu.addItem(makeSubmenuRoot("走过去坐下", submenu: seatMenu))
                    if controller.sceneActionController.phase != .idle {
                        let standItem = NSMenuItem(title: "起身", action: #selector(standUpFromSceneSeat), keyEquivalent: "")
                        standItem.target = self
                        menu.addItem(standItem)
                    }
                }
            }
        }

        return makeSubmenuRoot("空间与房间", submenu: menu)
    }

    // MARK: - 2. 角色与外观

    private func buildCharacterAndLookRootItem() -> NSMenuItem {
        let menu = NSMenu()

        let openItem = NSMenuItem(title: "更换 VRM 模型…", action: #selector(openModelPanel), keyEquivalent: "o")
        openItem.target = self
        menu.addItem(openItem)

        if controller.hasAnyOutfitControls || controller.hasHairStyleControls {
            let outfitMenu = NSMenu()
            for rule in controller.activeProfile.resolvedOutfitToggles where controller.isOutfitToggleSupported(rule) {
                let item = NSMenuItem(
                    title: rule.title,
                    action: #selector(toggleOutfitRule(_:)),
                    keyEquivalent: ""
                )
                item.target = self
                item.representedObject = rule.id
                item.state = controller.outfitState.isEnabled(rule.id) ? .on : .off
                outfitMenu.addItem(item)
            }
            if controller.hasHairStyleControls {
                if !outfitMenu.items.isEmpty {
                    outfitMenu.addItem(.separator())
                }
                for style in HairStyleOption.allCases {
                    let item = NSMenuItem(title: style.displayTitle, action: #selector(selectHairStyle(_:)), keyEquivalent: "")
                    item.target = self
                    item.representedObject = style.rawValue
                    item.state = (controller.outfitState.hairStyle == style) ? .on : .off
                    outfitMenu.addItem(item)
                }
            }
            if !outfitMenu.items.isEmpty {
                menu.addItem(makeSubmenuRoot("换装与发型", submenu: outfitMenu))
            }
        }

        menu.addItem(.separator())

        let lightMenu = NSMenu()
        for preset in LightingPreset.allCases {
            let item = NSMenuItem(title: preset.displayTitle, action: #selector(selectLightingPreset(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = preset.rawValue
            item.state = (controller.lightingPreset == preset) ? .on : .off
            lightMenu.addItem(item)
        }
        menu.addItem(makeSubmenuRoot("光影风格", submenu: lightMenu))

        let outlineMenu = NSMenu()
        for style in OutlineStyle.allCases {
            let item = NSMenuItem(title: style.displayTitle, action: #selector(selectOutlineStyle(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = style.rawValue
            item.state = (controller.outlineStyle == style) ? .on : .off
            outlineMenu.addItem(item)
        }
        menu.addItem(makeSubmenuRoot("描边样式", submenu: outlineMenu))

        // One-click daily photography & anime compositing presets + auto-discovered .cube LUTs
        let photoMenu = NSMenu()
        for preset in PhotographyPreset.allCases {
            let item = NSMenuItem(title: preset.displayTitle, action: #selector(selectPhotographyPreset(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = preset.rawValue
            item.state = (controller.photographyPreset == preset) ? .on : .off
            photoMenu.addItem(item)
        }
        let discoveredLUTs = CubeLUTLoader.discoverLUTs()
        if !discoveredLUTs.isEmpty {
            photoMenu.addItem(.separator())
            let noLUT = NSMenuItem(title: "自定义 LUT：无", action: #selector(selectCustomLUT(_:)), keyEquivalent: "")
            noLUT.target = self
            noLUT.representedObject = ""
            noLUT.state = (controller.photographyPostProcessor.activeLUTURL == nil) ? .on : .off
            photoMenu.addItem(noLUT)
            for lutURL in discoveredLUTs {
                let item = NSMenuItem(title: "LUT · \(lutURL.deletingPathExtension().lastPathComponent)", action: #selector(selectCustomLUT(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = lutURL.path
                item.state = (controller.photographyPostProcessor.activeLUTURL?.path == lutURL.path) ? .on : .off
                photoMenu.addItem(item)
            }
        }
        let photoTitle = (controller.photographyPreset != .off || controller.photographyPostProcessor.activeLUTURL != nil)
            ? "摄影风格（已开启）"
            : "摄影风格"
        menu.addItem(makeSubmenuRoot(photoTitle, submenu: photoMenu))

        return makeSubmenuRoot("角色与外观", submenu: menu)
    }

    // MARK: - 3. 动作与表情

    private func buildActionAndExpressionRootItem() -> NSMenuItem {
        let menu = NSMenu()

        // Base poses (only show author AFK prop modes if this model has AFK assets)
        let hasAFKClip = controller.poseController.animationPlayer.clip(named: "afk_loop") != nil
        let visiblePoses: [PetPoseMode] = hasAFKClip
            ? PetPoseMode.allCases
            : [.stand, .sit, .crouch, .prone]

        let poseMenu = NSMenu()
        for mode in visiblePoses {
            let item = NSMenuItem(title: shortPoseTitle(mode), action: #selector(selectPoseMode(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = mode.rawValue
            item.state = (controller.poseMode == mode) ? .on : .off
            poseMenu.addItem(item)
        }
        menu.addItem(makeSubmenuRoot("基础姿态", submenu: poseMenu))

        // Expressions & moods
        let exprMenu = NSMenu()
        let presets: [(String, VRMExpressionPreset?)] = [
            ("自然默认", nil),
            ("开心", .happy),
            ("生气", .angry),
            ("委屈", .sad),
            ("放松", .relaxed),
        ]
        for (label, preset) in presets {
            let item = NSMenuItem(title: label, action: #selector(selectPresetMood(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = preset?.rawValue ?? "__neutral__"
            let isSelected = (controller.activeCustomExpression == nil) && (controller.activePresetMood == preset)
            item.state = isSelected ? .on : .off
            exprMenu.addItem(item)
        }
        if !controller.recipeStore.availableFaceRecipes.isEmpty {
            exprMenu.addItem(.separator())
            for entry in controller.recipeStore.availableFaceRecipes {
                let item = NSMenuItem(title: entry.title, action: #selector(selectCustomExpression(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = entry.id
                item.state = (controller.activeCustomExpression == entry.id) ? .on : .off
                exprMenu.addItem(item)
            }
        }
        menu.addItem(makeSubmenuRoot("表情与心情", submenu: exprMenu))

        // Single-level hand gesture list
        let handMenu = NSMenu()
        for preset in HandGesturePreset.allCases {
            let item = NSMenuItem(title: preset.displayTitle, action: #selector(selectBothHandGesture(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = preset.rawValue
            item.state = (controller.leftHandGesture == preset && controller.rightHandGesture == preset) ? .on : .off
            handMenu.addItem(item)
        }
        menu.addItem(makeSubmenuRoot("手势", submenu: handMenu))

        // Standard .vrma animation
        menu.addItem(.separator())
        let playVRMAItem = NSMenuItem(title: "播放动作文件 (.vrma)…", action: #selector(openVRMAPanel), keyEquivalent: "")
        playVRMAItem.target = self
        menu.addItem(playVRMAItem)
        if controller.isVRMAActive {
            let stopVRMAItem = NSMenuItem(
                title: "停止动作（\(controller.activeVRMAName ?? "播放中")）",
                action: #selector(stopVRMAPlayback),
                keyEquivalent: ""
            )
            stopVRMAItem.target = self
            stopVRMAItem.state = .on
            menu.addItem(stopVRMAItem)
        }

        return makeSubmenuRoot("动作与表情", submenu: menu)
    }

    // MARK: - 4. 窗口与交互

    private func buildWindowAndInteractionRootItem() -> NSMenuItem {
        let menu = NSMenu()

        let camMenu = NSMenu()
        for preset in CameraViewPreset.allCases {
            let item = NSMenuItem(title: preset.displayTitle, action: #selector(selectCameraViewPreset(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = preset.rawValue
            camMenu.addItem(item)
        }
        camMenu.addItem(.separator())
        let resetCamItem = NSMenuItem(title: "重置视角（或双击窗口）", action: #selector(resetCamera), keyEquivalent: "")
        resetCamItem.target = self
        camMenu.addItem(resetCamItem)
        menu.addItem(makeSubmenuRoot("镜头视角", submenu: camMenu))

        menu.addItem(.separator())
        menu.addItem(makeToggleItem("头发与衣物物理", action: #selector(toggleSpringBone), isOn: controller.springBoneEnabled))
        menu.addItem(makeToggleItem("自动眨眼", action: #selector(toggleAutoBlink), isOn: controller.autoBlinkEnabled))
        menu.addItem(makeToggleItem("视线跟随鼠标", action: #selector(toggleEyeTracking), isOn: controller.eyeTrackingEnabled))
        menu.addItem(makeToggleItem(
            "说话手势与情绪微动作",
            action: #selector(toggleSpeechGestures),
            isOn: controller.animationMixer.speechGestureLayer.enabled
        ))
        menu.addItem(.separator())
        menu.addItem(makeToggleItem(
            "智能动态帧率省电（待机 30fps）",
            action: #selector(toggleAdaptiveFramePacing),
            isOn: controller.framePacingMode == .adaptive
        ))

        return makeSubmenuRoot("窗口与交互", submenu: menu)
    }

    // MARK: - Runtime Hot-Reload Action

    /// `⌘R` — re-reads `profiles/*.json`, `animations.json` and `vfx/*.vfx.json` with no Swift rebuild.
    @objc func reloadRuntimeConfigsAction() {
        let summary = controller.reloadRuntimeConfigs()
        updateStatusBarTitle()
        refreshMenus()
        AppLogger.shared.info("HotReload", "⌘R hot reload -> \(summary)")
    }

    // MARK: - Helpers

    private func shortPoseTitle(_ mode: PetPoseMode) -> String {
        switch mode {
        case .stand: return "站立"
        case .sit: return "坐姿"
        case .crouch: return "蹲姿"
        case .prone: return "趴卧"
        case .afkBook: return "浮空阅读"
        case .afkTea: return "下午茶会"
        }
    }

    func makeSubmenuRoot(_ title: String, submenu: NSMenu) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        item.submenu = submenu
        return item
    }

    func makeToggleItem(_ title: String, action: Selector, isOn: Bool) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
        item.target = self
        item.state = isOn ? .on : .off
        return item
    }
}

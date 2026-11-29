import Darwin
import Foundation
import VRMMetalKit

extension VMCTrackingController {
    // MARK: - ARKit 52 / VRM BlendShape Normalization & Anime Upper-Face Bridge

    func applyBlendShapes(
        _ rawShapes: [String: Float],
        on exprCtrl: VRMExpressionController,
        expressionMixer: ExpressionMixer,
        mask: VMCFaceChannelMask = .all
    ) {
        var arkitShapes: [String: Float] = [:]
        var vrmPresets: [VRMExpressionPreset: Float] = [:]
        var customShapes: [String: Float] = [:]

        for (rawName, rawValue) in rawShapes {
            let value = min(max(rawValue, 0.0), 1.0)
            let lower = rawName.lowercased()
            if let canonicalARKit = Self.arkitKeyLookup[lower] {
                if mask.allows(arkitKey: canonicalARKit) {
                    arkitShapes[canonicalARKit] = value
                }
            } else if let preset = VMCDriver.expressionPreset(blendShapeName: rawName) {
                if mask == .all || !Self.arkitOverlappingPresets.contains(preset) {
                    vrmPresets[preset] = value
                }
            } else if !rawName.hasPrefix(AssetRecipeStore.outfitMorphInternalPrefix) {
                customShapes[rawName] = value
            }
        }

        let useARKitPerfectSync = !arkitShapes.isEmpty
        if useARKitPerfectSync {
            sanitizeARKitShapes(&arkitShapes, exprCtrl: exprCtrl, mask: mask)
            let payload = ARKitFaceBlendShapes(
                timestamp: Date().timeIntervalSinceReferenceDate,
                shapes: arkitShapes
            )
            expressionMixer.faceDriver.update(blendShapes: payload, controller: exprCtrl, maxAge: 1.0)
            hasAppliedARKitShapes = true
            applyAnimeUpperFaceBridge(from: arkitShapes, on: exprCtrl, mask: mask)
        }

        let fullPerfectSyncActive = useARKitPerfectSync && arkitShapes.count >= 4
            && expressionMixer.faceDriver.perfectSyncCapability == .full

        let nextPresetKeys = Set(vrmPresets.keys.filter { !fullPerfectSyncActive || !Self.arkitOverlappingPresets.contains($0) })
        for stalePreset in appliedVMCPresets.subtracting(nextPresetKeys) {
            exprCtrl.setExpressionWeight(stalePreset, weight: 0.0)
        }
        for preset in nextPresetKeys {
            exprCtrl.setExpressionWeight(preset, weight: vrmPresets[preset] ?? 0.0)
        }
        appliedVMCPresets = nextPresetKeys

        let nextCustomKeys = Set(customShapes.keys)
        for staleCustom in appliedVMCCustomKeys.subtracting(nextCustomKeys) {
            exprCtrl.setCustomExpressionWeight(staleCustom, weight: 0.0)
        }
        for (name, value) in customShapes {
            exprCtrl.setCustomExpressionWeight(name, weight: value)
        }
        appliedVMCCustomKeys = nextCustomKeys
    }

    private func sanitizeARKitShapes(
        _ shapes: inout [String: Float],
        exprCtrl: VRMExpressionController,
        mask: VMCFaceChannelMask
    ) {
        let jawOpen = shapes[ARKitFaceBlendShapes.jawOpen] ?? 0.0
        if let close = shapes[ARKitFaceBlendShapes.mouthClose], close > 0 {
            let capFactor: Float = (mask == .speechAudio) ? 0.35 : 0.95
            shapes[ARKitFaceBlendShapes.mouthClose] = min(close, jawOpen * capFactor)
        }

        if !mask.contains(.eyesAndBlink) {
            let blinkAll = exprCtrl.weight(for: .blink)
            let blinkL = min(max(max(blinkAll, exprCtrl.weight(for: .blinkLeft)), 0.0), 1.0)
            let blinkR = min(max(max(blinkAll, exprCtrl.weight(for: .blinkRight)), 0.0), 1.0)
            if blinkL > 0.001 {
                if let w = shapes[ARKitFaceBlendShapes.eyeWideLeft] {
                    shapes[ARKitFaceBlendShapes.eyeWideLeft] = w * (1.0 - blinkL)
                }
                if let s = shapes[ARKitFaceBlendShapes.eyeSquintLeft] {
                    shapes[ARKitFaceBlendShapes.eyeSquintLeft] = s * (1.0 - blinkL * 0.75)
                }
            }
            if blinkR > 0.001 {
                if let w = shapes[ARKitFaceBlendShapes.eyeWideRight] {
                    shapes[ARKitFaceBlendShapes.eyeWideRight] = w * (1.0 - blinkR)
                }
                if let s = shapes[ARKitFaceBlendShapes.eyeSquintRight] {
                    shapes[ARKitFaceBlendShapes.eyeSquintRight] = s * (1.0 - blinkR * 0.75)
                }
            }
        }

        func resolveOpposition(_ aKey: String, _ bKey: String) {
            let a = shapes[aKey] ?? 0.0
            let b = shapes[bKey] ?? 0.0
            guard a > 0.01 && b > 0.01 else { return }
            let overlap = min(a, b) * 0.75
            shapes[aKey] = max(0.0, a - overlap)
            shapes[bKey] = max(0.0, b - overlap)
        }
        resolveOpposition(ARKitFaceBlendShapes.mouthSmileLeft, ARKitFaceBlendShapes.mouthFrownLeft)
        resolveOpposition(ARKitFaceBlendShapes.mouthSmileRight, ARKitFaceBlendShapes.mouthFrownRight)
        resolveOpposition(ARKitFaceBlendShapes.browDownLeft, ARKitFaceBlendShapes.browOuterUpLeft)
        resolveOpposition(ARKitFaceBlendShapes.browDownRight, ARKitFaceBlendShapes.browOuterUpRight)
        resolveOpposition(ARKitFaceBlendShapes.browDownLeft, ARKitFaceBlendShapes.browInnerUp)
        resolveOpposition(ARKitFaceBlendShapes.browDownRight, ARKitFaceBlendShapes.browInnerUp)
    }

    private func applyAnimeUpperFaceBridge(
        from shapes: [String: Float],
        on exprCtrl: VRMExpressionController,
        mask: VMCFaceChannelMask
    ) {
        guard mask.contains(.upperFace) else { return }

        let browOuter = 0.5 * ((shapes[ARKitFaceBlendShapes.browOuterUpLeft] ?? 0) + (shapes[ARKitFaceBlendShapes.browOuterUpRight] ?? 0))
        let browInner = shapes[ARKitFaceBlendShapes.browInnerUp] ?? 0
        let browDown = 0.5 * ((shapes[ARKitFaceBlendShapes.browDownLeft] ?? 0) + (shapes[ARKitFaceBlendShapes.browDownRight] ?? 0))
        let smile = 0.5 * ((shapes[ARKitFaceBlendShapes.mouthSmileLeft] ?? 0) + (shapes[ARKitFaceBlendShapes.mouthSmileRight] ?? 0))
        let frown = 0.5 * ((shapes[ARKitFaceBlendShapes.mouthFrownLeft] ?? 0) + (shapes[ARKitFaceBlendShapes.mouthFrownRight] ?? 0))
        let jawOpen = shapes[ARKitFaceBlendShapes.jawOpen] ?? 0

        let blinkMax = min(max(max(exprCtrl.weight(for: .blink), max(exprCtrl.weight(for: .blinkLeft), exprCtrl.weight(for: .blinkRight))), 0.0), 1.0)
        let eyeYield = 1.0 - blinkMax

        func clamp01(_ v: Float) -> Float { min(max(v, 0.0), 1.0) }

        let angerScore = clamp01((browDown - browInner * 0.55) * 1.45)
        let sadScore = clamp01(browInner * 1.45 + frown * 0.70 - smile * 0.55 - angerScore * 0.4)
        let cheekyScore = clamp01(browInner * 1.15 * clamp01(smile * 2.2 + 0.35) - frown * 0.9 - angerScore * 0.6)
        let upScore = clamp01(browOuter * 1.10 + jawOpen * 0.22 - angerScore * 0.85 - sadScore * 0.45)

        let eyesAngryW = clamp01(angerScore * 0.72) * eyeYield
        let browAngryW = clamp01(angerScore * 0.92 - eyesAngryW * 0.90)
        let eyesSarcasticW = clamp01(cheekyScore * 0.62) * eyeYield
        let browPerplexW = clamp01(sadScore * 0.95 - eyesSarcasticW * 0.45)
        let browPerplex2W = clamp01(cheekyScore * 0.80)
        let browUpW = clamp01(upScore * 0.92)
        let smileBoostW = clamp01((smile - 0.28) * 0.55)

        let targets: [String: Float] = [
            "eyebrow up": browUpW,
            "eyebrow angry": browAngryW,
            "eyebrow perplex": browPerplexW,
            "eyebrow perplex2": browPerplex2W,
            "eyes angry": eyesAngryW,
            "eyes sarcastic": eyesSarcasticW,
            "mouth smile2": smileBoostW,
        ]

        let alpha: Float = appliedAnimeBridgeWeights.isEmpty ? 1.0 : 0.35
        for (name, target) in targets {
            let prev = appliedAnimeBridgeWeights[name] ?? 0.0
            let next = prev + (target - prev) * alpha
            let cleaned = next < 0.003 ? 0.0 : next
            appliedAnimeBridgeWeights[name] = cleaned
            exprCtrl.setCustomExpressionWeight(name, weight: cleaned)
        }
    }

    func clearAppliedExpressions(on renderer: VRMRenderer, expressionMixer: ExpressionMixer) {
        guard let exprCtrl = renderer.expressionController else {
            appliedVMCPresets.removeAll()
            appliedVMCCustomKeys.removeAll()
            appliedAnimeBridgeWeights.removeAll()
            hasAppliedARKitShapes = false
            return
        }
        if hasAppliedARKitShapes {
            let zeros = Dictionary(uniqueKeysWithValues: ARKitFaceBlendShapes.allKeys.map { ($0, Float(0)) })
            expressionMixer.faceDriver.update(
                blendShapes: ARKitFaceBlendShapes(timestamp: Date().timeIntervalSinceReferenceDate, shapes: zeros),
                controller: exprCtrl,
                maxAge: 1.0
            )
            hasAppliedARKitShapes = false
        }
        for (name, _) in appliedAnimeBridgeWeights {
            exprCtrl.setCustomExpressionWeight(name, weight: 0.0)
        }
        appliedAnimeBridgeWeights.removeAll()
        for preset in appliedVMCPresets {
            exprCtrl.setExpressionWeight(preset, weight: 0.0)
        }
        appliedVMCPresets.removeAll()

        for name in appliedVMCCustomKeys {
            exprCtrl.setCustomExpressionWeight(name, weight: 0.0)
        }
        appliedVMCCustomKeys.removeAll()
    }

    // MARK: - Local Network IPv4 Discovery

    /// Returns non-loopback local IPv4 addresses sorted with Wi-Fi / Ethernet (`en*`) first.
    static func localIPv4Addresses() -> [String] {
        var ifaddrPointer: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddrPointer) == 0, let first = ifaddrPointer else { return [] }
        defer { freeifaddrs(ifaddrPointer) }

        var preferred: [(name: String, ip: String)] = []
        var fallback: [(name: String, ip: String)] = []

        var cursor: UnsafeMutablePointer<ifaddrs>? = first
        while let ptr = cursor {
            let iface = ptr.pointee
            cursor = iface.ifa_next

            let flags = Int32(iface.ifa_flags)
            guard (flags & IFF_UP) != 0, (flags & IFF_LOOPBACK) == 0,
                  let addr = iface.ifa_addr, addr.pointee.sa_family == UInt8(AF_INET) else {
                continue
            }

            var hostBuffer = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            let result = getnameinfo(
                addr,
                socklen_t(addr.pointee.sa_len),
                &hostBuffer,
                socklen_t(hostBuffer.count),
                nil,
                0,
                NI_NUMERICHOST
            )
            guard result == 0 else { continue }
            let ipLen = hostBuffer.firstIndex(of: 0) ?? hostBuffer.count
            let ip = String(decoding: hostBuffer.prefix(ipLen).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            guard !ip.hasPrefix("127."), !ip.hasPrefix("169.254.") else { continue }

            let name = String(cString: iface.ifa_name)
            if name.hasPrefix("en") {
                preferred.append((name, ip))
            } else if !name.hasPrefix("utun") && !name.hasPrefix("awdl") && !name.hasPrefix("llw") {
                fallback.append((name, ip))
            }
        }

        preferred.sort { $0.name < $1.name }
        fallback.sort { $0.name < $1.name }

        var seen = Set<String>()
        var ordered: [String] = []
        for entry in preferred + fallback {
            if seen.insert(entry.ip).inserted {
                ordered.append(entry.ip)
            }
        }
        return ordered
    }

    static func primaryLocalIPv4() -> String? {
        localIPv4Addresses().first
    }
}

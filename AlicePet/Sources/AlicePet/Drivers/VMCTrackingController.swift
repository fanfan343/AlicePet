import Darwin
import Foundation
import VRMMetalKit
import simd

/// Channel mask controlling which ARKit facial regions a VMC stream is allowed to drive.
/// Keeps speech lip-sync decoupled from eye LookAt and procedural Auto-Blink.
struct VMCFaceChannelMask: OptionSet, Sendable {
    let rawValue: UInt8

    static let lowerFace = VMCFaceChannelMask(rawValue: 1 << 0)    // jaw*, mouth*, tongueOut, noseSneer*
    static let upperFace = VMCFaceChannelMask(rawValue: 1 << 1)    // brow*, cheek*, eyeSquint*, eyeWide*
    static let eyesAndBlink = VMCFaceChannelMask(rawValue: 1 << 2) // eyeBlink*, eyeLook*

    static let speechAudio: VMCFaceChannelMask = [.lowerFace, .upperFace]
    static let all: VMCFaceChannelMask = [.lowerFace, .upperFace, .eyesAndBlink]

    func allows(arkitKey: String) -> Bool {
        if self == .all { return true }
        if arkitKey.hasPrefix("eyeBlink") || arkitKey.hasPrefix("eyeLook") {
            return contains(.eyesAndBlink)
        }
        if arkitKey.hasPrefix("brow") || arkitKey.hasPrefix("cheek")
            || arkitKey.hasPrefix("eyeSquint") || arkitKey.hasPrefix("eyeWide") {
            return contains(.upperFace)
        }
        return contains(.lowerFace)
    }
}

/// Receives VMC / OSC UDP packets (e.g. from iPhone TrueDepth apps like Waidayo / iFacialMocap
/// or desktop trackers like XR Animator / VSeeFace) and drives bones + 52 ARKit PerfectSync /
/// VRM preset expressions cleanly without fighting idle animations or outfit morphs.
@MainActor
final class VMCTrackingController {
    static let defaultPort: UInt16 = 39539
    static let secondaryPort: UInt16 = 39540
    static let defaultMaxAge: TimeInterval = 1.0

    let driver: VMCDriver
    private var receiver: VMCReceiver?
    private var statusTimer: Timer?

    private(set) var isListening: Bool = false
    private(set) var port: UInt16 = VMCTrackingController.defaultPort
    private(set) var boundPort: UInt16?
    private(set) var isReceivingFrames: Bool = false

    var appliesHipsPosition: Bool {
        get { driver.appliesHipsPosition }
        set { driver.appliesHipsPosition = newValue }
    }
    /// Enables proportional 2-Bone Arm IK & torso/head anti-clipping whenever incoming VMC packets
    /// include non-zero FK joint positions (e.g. ARDY Mini); automatically no-ops on rotation-only streams.
    var enablesProportionalArmIK: Bool = true

    var packetCount: Int { receiver?.packetCount ?? 0 }
    var decodeErrorCount: Int { receiver?.decodeErrorCount ?? 0 }
    var receivedBoneCount: Int { driver.frame.bones.count }
    var receivedBlendShapeCount: Int { driver.frame.blendShapes.count }

    var onStatusChanged: (() -> Void)?
    var onError: ((String) -> Void)?

    var appliedVMCPresets: Set<VRMExpressionPreset> = []
    var appliedVMCCustomKeys: Set<String> = []
    var appliedAnimeBridgeWeights: [String: Float] = [:]
    var hasAppliedARKitShapes: Bool = false
    private var wasDrivingStream: Bool = false

    /// Latest continuous world-space root XZ position (VRM meters) received via `/VMC/Ext/Root/Pos`,
    /// used by Picture-World mode to walk Alice naturally across the 3D room floor.
    var latestWorldRootXZ: SIMD2<Float>? {
        guard isListening, hasFreshFrame, let root = driver.frame.root else { return nil }
        let p = driver.convention.convert(position: root.position)
        return SIMD2<Float>(p.x, p.z)
    }

    /// Instantaneous speech energy in `[0, 1]` derived from live mouth/jaw blendshapes
    /// (used by `SpeechGestureLayer` to drive procedural talking-hands beats).
    var speechEnergy: Float {
        guard isListening, hasFreshFrame else { return 0 }
        let shapes = driver.frame.blendShapes
        guard !shapes.isEmpty else { return 0 }
        var peak: Float = 0
        for (rawKey, val) in shapes {
            let k = rawKey.lowercased()
            if k == "jawopen" || k == "aa" || k == "a" || k == "oh" || k == "o" || k == "mouthopen" {
                peak = max(peak, val)
            }
        }
        return min(max(peak, 0), 1)
    }
    var skirtClearanceScale: Float? = nil
    private(set) var lastArmIKDiagnostics: [ArmIKRetargeter.ArmDiagnostics] = []
    private var restWorldCacheModelID: ObjectIdentifier?
    private var restWorldCache: [VRMHumanoidBone: simd_quatf] = [:]

    /// Case-insensitive + `_L`/`_R` suffix lookup table mapping sender blendshape names
    /// (e.g. `EyeBlinkLeft`, `eyeBlinkLeft`, `eyeBlink_L`) to canonical `ARKitFaceBlendShapes` keys.
    static let arkitKeyLookup: [String: String] = {
        var map: [String: String] = [:]
        for key in ARKitFaceBlendShapes.allKeys {
            map[key.lowercased()] = key
            if key.hasSuffix("Left") {
                let stem = String(key.dropLast(4)).lowercased()
                map["\(stem)_l"] = key
            } else if key.hasSuffix("Right") {
                let stem = String(key.dropLast(5)).lowercased()
                map["\(stem)_r"] = key
            }
        }
        return map
    }()

    /// VRM standard presets that overlap directly with ARKit 52 facial muscles.
    /// Skipped when the sender provides ARKit 52 channels on a full-PerfectSync model to avoid double-morphing.
    static let arkitOverlappingPresets: Set<VRMExpressionPreset> = [
        .aa, .ih, .ou, .ee, .oh,
        .blink, .blinkLeft, .blinkRight,
        .lookUp, .lookDown, .lookLeft, .lookRight,
    ]

    init() {
        let driver = VMCDriver(convention: .flipX)
        driver.appliesHipsPosition = false
        driver.maxAge = Self.defaultMaxAge
        self.driver = driver
    }

    /// Starts UDP listening on the requested port (`0` selects an ephemeral port for testing).
    /// Returns `true` if the UDP socket bound successfully.
    @discardableResult
    func start(port: UInt16 = VMCTrackingController.defaultPort, waitReadyTimeout: TimeInterval = 1.5) -> Bool {
        stop()

        self.port = port
        driver.reset()
        driver.maxAge = Self.defaultMaxAge

        let receiver = VMCReceiver(port: port, driver: driver)
        receiver.onError = { [weak self] error in
            let message = error.localizedDescription
            Task { @MainActor [weak self] in
                guard let self, self.isListening else { return }
                AppLogger.shared.error("VMC", "UDP receiver error: \(message)")
                // Only tear down and alert on fatal listener errors (not isolated malformed datagrams)
                if case VMCReceiver.ReceiverError.listenerFailed = error {
                    self.stop()
                    self.onError?(message)
                }
            }
        }

        do {
            try receiver.start()
        } catch {
            let msg = "无法启动 VMC 监听 (UDP \(port))：\(error.localizedDescription)"
            AppLogger.shared.error("VMC", msg)
            onError?(msg)
            return false
        }

        let ready = receiver.waitUntilReady(timeout: waitReadyTimeout)
        guard ready, let actualPort = receiver.boundPort else {
            receiver.stop()
            let msg = "VMC UDP 端口 \(port) 绑定超时或被其他应用占用，请检查是否已有 VMC 接收端在运行或授予本地网络权限。"
            AppLogger.shared.error("VMC", msg)
            onError?(msg)
            return false
        }

        self.receiver = receiver
        self.boundPort = actualPort
        self.port = actualPort
        self.isListening = true
        self.isReceivingFrames = false
        self.wasDrivingStream = false

        startStatusTimer()
        let lanIP = Self.primaryLocalIPv4() ?? "127.0.0.1"
        AppLogger.shared.info("VMC", "Listening for VMC/OSC on UDP \(lanIP):\(actualPort) (appliesHipsPosition=\(appliesHipsPosition))")
        onStatusChanged?()
        return true
    }

    func stop(renderer: VRMRenderer? = nil, expressionMixer: ExpressionMixer? = nil) {
        let wasListening = isListening
        statusTimer?.invalidate()
        statusTimer = nil

        receiver?.stop()
        receiver = nil
        driver.reset()

        isListening = false
        boundPort = nil
        isReceivingFrames = false
        wasDrivingStream = false

        if let renderer, let expressionMixer {
            clearAppliedExpressions(on: renderer, expressionMixer: expressionMixer)
            renderer.lookAtController?.enabled = true
        } else {
            appliedVMCPresets.removeAll()
            appliedVMCCustomKeys.removeAll()
            hasAppliedARKitShapes = false
        }

        if wasListening {
            AppLogger.shared.info("VMC", "Stopped VMC/OSC UDP receiver")
            onStatusChanged?()
        }
    }

    /// Returns `true` when a fresh VMC packet arrived within `driver.maxAge`.
    var hasFreshFrame: Bool {
        guard isListening else { return false }
        let ts = driver.frame.receivedAt
        guard ts > 0 else { return false }
        let maxAge = driver.maxAge ?? Self.defaultMaxAge
        return (Date().timeIntervalSinceReferenceDate - ts) <= maxAge
    }

    /// Applies the latest VMC bones and normalized ARKit / VRM expressions to the avatar.
    /// Returns `true` if a fresh VMC frame was actively applied.
    @discardableResult
    func apply(to model: VRMModel, renderer: VRMRenderer, expressionMixer: ExpressionMixer) -> Bool {
        guard isListening else { return false }

        // Apply bones via VRMMetalKit's VMCDriver (pass controller: nil so we handle ARKit 52 normalization below)
        let applied = driver.apply(to: model, controller: nil)
        guard applied else {
            if wasDrivingStream {
                wasDrivingStream = false
                clearAppliedExpressions(on: renderer, expressionMixer: expressionMixer)
                renderer.lookAtController?.enabled = true
            }
            return false
        }

        wasDrivingStream = true
        let snapshot = driver.frame
        if enablesProportionalArmIK {
            lastArmIKDiagnostics = ArmIKRetargeter.apply(
                to: model,
                frame: snapshot,
                convention: driver.convention,
                skirtClearanceScale: skirtClearanceScale
            )
        } else {
            lastArmIKDiagnostics = []
        }

        // Disable procedural LookAt while VMC is driving eyes/head so it never overwrites VMC eye bones
        if renderer.lookAtController?.enabled == true {
            renderer.lookAtController?.enabled = false
        }

        if let exprCtrl = renderer.expressionController, !snapshot.blendShapes.isEmpty {
            applyBlendShapes(snapshot.blendShapes, on: exprCtrl, expressionMixer: expressionMixer)
        }

        if !isReceivingFrames {
            isReceivingFrames = true
            onStatusChanged?()
        }
        return true
    }

    /// Applies ONLY humanoid bones from this VMC channel (used by AnimationMixer Layer 0).
    /// When `boneFilter` is provided, bones outside the filter are snapshotted before the driver
    /// overwrite and restored immediately after, so procedural lower-body posing (e.g. seated
    /// Picture-World idle) survives while only the selected upper body follows the stream.
    @discardableResult
    func applyBonesOnly(to model: VRMModel, boneFilter: Set<VRMHumanoidBone>? = nil) -> Bool {
        guard isListening else { return false }

        var preserved: [(index: Int, translation: SIMD3<Float>, rotation: simd_quatf)] = []
        if let boneFilter, let humanoid = model.humanoid {
            preserved.reserveCapacity(humanoid.humanBones.count)
            for (bone, ref) in humanoid.humanBones
            where ref.node < model.nodes.count && !boneFilter.contains(bone) {
                let node = model.nodes[ref.node]
                preserved.append((ref.node, node.translation, node.rotation))
            }
        }

        let applied = driver.apply(to: model, controller: nil)
        if applied {
            for snapshot in preserved {
                let node = model.nodes[snapshot.index]
                node.translation = snapshot.translation
                node.rotation = snapshot.rotation
                node.updateLocalMatrix()
            }
            if enablesProportionalArmIK {
                lastArmIKDiagnostics = ArmIKRetargeter.apply(
                    to: model,
                    frame: driver.frame,
                    convention: driver.convention,
                    skirtClearanceScale: skirtClearanceScale
                )
            } else {
                lastArmIKDiagnostics = []
            }
            if !isReceivingFrames {
                isReceivingFrames = true
                onStatusChanged?()
            }
        }
        return applied
    }

    /// Applies selected humanoid bones ADDITIVELY on top of the model's current pose
    /// (used by AnimationMixer Layer 1 so speech head nods compose cleanly over full-body AI motion).
    @discardableResult
    func applyBonesAdditive(
        to model: VRMModel,
        bones: Set<VRMHumanoidBone>,
        weight: Float
    ) -> Bool {
        guard isListening, hasFreshFrame, weight > 0.0001, let humanoid = model.humanoid else {
            return false
        }
        ensureRestWorldCache(for: model, humanoid: humanoid)

        let snapshot = driver.frame
        let clampedWeight = min(max(weight, 0.0), 1.5)
        let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var touched = false

        for bone in bones {
            guard let transform = snapshot.bones[bone],
                  let index = humanoid.getBoneNode(bone), index < model.nodes.count,
                  let restWorld = restWorldCache[bone] else {
                continue
            }
            let node = model.nodes[index]
            let delta = driver.convention.convert(rotation: transform.rotation)
            let deltaLocal = simd_normalize(restWorld.inverse * delta * restWorld)
            let scaledDelta = simd_slerp(identity, deltaLocal, min(clampedWeight, 1.0))
            node.rotation = simd_normalize(node.rotation * scaledDelta)
            node.updateLocalMatrix()
            touched = true
        }

        if touched {
            for node in model.nodes where node.parent == nil {
                node.updateWorldTransform()
            }
            if !isReceivingFrames {
                isReceivingFrames = true
                onStatusChanged?()
            }
        }
        return touched
    }

    /// Applies ONLY blendshapes (52 ARKit PerfectSync / VRM presets) from this VMC channel
    /// (used by AnimationMixer Layer 2).
    @discardableResult
    func applyBlendShapesOnly(
        on renderer: VRMRenderer,
        expressionMixer: ExpressionMixer,
        mask: VMCFaceChannelMask = .all
    ) -> Bool {
        guard isListening, hasFreshFrame else {
            clearBlendShapesIfNeeded(on: renderer, expressionMixer: expressionMixer)
            return false
        }
        let snapshot = driver.frame
        guard !snapshot.blendShapes.isEmpty, let exprCtrl = renderer.expressionController else {
            clearBlendShapesIfNeeded(on: renderer, expressionMixer: expressionMixer)
            return false
        }
        wasDrivingStream = true
        applyBlendShapes(snapshot.blendShapes, on: exprCtrl, expressionMixer: expressionMixer, mask: mask)
        if !isReceivingFrames {
            isReceivingFrames = true
            onStatusChanged?()
        }
        return true
    }

    /// Zeroes out any blendshapes previously written by this channel when another face layer takes over or stream stops.
    func clearBlendShapesIfNeeded(on renderer: VRMRenderer, expressionMixer: ExpressionMixer) {
        guard hasAppliedARKitShapes || !appliedVMCPresets.isEmpty || !appliedVMCCustomKeys.isEmpty || wasDrivingStream else {
            return
        }
        wasDrivingStream = false
        clearAppliedExpressions(on: renderer, expressionMixer: expressionMixer)
    }

    private func ensureRestWorldCache(for model: VRMModel, humanoid: VRMHumanoid) {
        let modelID = ObjectIdentifier(model)
        if restWorldCacheModelID == modelID { return }
        restWorldCacheModelID = modelID
        restWorldCache.removeAll()
        for (bone, ref) in humanoid.humanBones where ref.node < model.nodes.count {
            var rot = model.nodes[ref.node].initialRotation
            var cursor = model.nodes[ref.node].parent
            while let parent = cursor {
                rot = parent.initialRotation * rot
                cursor = parent.parent
            }
            restWorldCache[bone] = simd_normalize(rot)
        }
    }

    private func startStatusTimer() {
        statusTimer?.invalidate()
        statusTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.isListening else { return }
                let fresh = self.hasFreshFrame
                if fresh != self.isReceivingFrames {
                    self.isReceivingFrames = fresh
                    AppLogger.shared.info("VMC", fresh
                        ? "Receiving VMC stream (packets=\(self.packetCount), bones=\(self.receivedBoneCount), blendShapes=\(self.receivedBlendShapeCount))"
                        : "VMC stream idle (waiting for packets on UDP \(self.port))")
                    self.onStatusChanged?()
                }
            }
        }
    }
}

import Foundation

/// User-selectable frame pacing mode for balancing battery life and visual fluidity.
enum FramePacingMode: String, CaseIterable {
    case adaptive
    case fixed60

    var displayTitle: String {
        switch self {
        case .adaptive: return "智能动态帧率省电"
        case .fixed60: return "锁定 60 FPS"
        }
    }
}

/// Snapshot of runtime activity signals used to pick the target `MTKView` cadence.
struct FramePacingSignals: Equatable {
    var isWindowVisible: Bool
    var isLowPowerModeEnabled: Bool
    var hasActiveMotionStream: Bool
    var hasActiveGaussianRender: Bool
    var hasRecentInteraction: Bool
    /// True while a heavy one-shot GPU job (e.g. Core ML room reconstruction) hogs the device.
    var isHeavyComputeActive: Bool = false
}

/// Target render cadence decided by `FramePacingPolicy`.
struct FramePacingDecision: Equatable {
    let isPaused: Bool
    let preferredFPS: Int
    let tierLabel: String
}

/// Pure policy mapping live desktop-companion activity to clean divisors of 60 Hz (`60` / `30` / `20` / `0`).
enum FramePacingPolicy {
    static let activeFPS: Int = 60
    static let idleFPS: Int = 30
    static let lowPowerIdleFPS: Int = 20
    /// Cadence used while Core ML room-build competes for the GPU (keeps the preview alive but cheap).
    static let heavyComputeFPS: Int = 15
    static let defaultInteractionBoostSeconds: TimeInterval = 2.5

    static func evaluate(mode: FramePacingMode, signals: FramePacingSignals) -> FramePacingDecision {
        guard signals.isWindowVisible else {
            return FramePacingDecision(isPaused: true, preferredFPS: 0, tierLabel: "occluded")
        }
        if signals.isHeavyComputeActive {
            return FramePacingDecision(isPaused: false, preferredFPS: heavyComputeFPS, tierLabel: "compute15")
        }
        if mode == .fixed60 {
            return FramePacingDecision(isPaused: false, preferredFPS: activeFPS, tierLabel: "fixed60")
        }
        if signals.hasRecentInteraction
            || signals.hasActiveMotionStream
            || signals.hasActiveGaussianRender {
            return FramePacingDecision(isPaused: false, preferredFPS: activeFPS, tierLabel: "active60")
        }
        if signals.isLowPowerModeEnabled {
            return FramePacingDecision(isPaused: false, preferredFPS: lowPowerIdleFPS, tierLabel: "idle20-lpm")
        }
        return FramePacingDecision(isPaused: false, preferredFPS: idleFPS, tierLabel: "idle30")
    }
}

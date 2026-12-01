import Darwin
import Foundation
import Metal

/// Fixed-capacity ring buffer. `append` mutates in place (zero allocation);
/// aggregation helpers only run on the 1 Hz snapshot path.
struct RingBuffer<Element> {
    let capacity: Int
    private var storage: [Element]
    private var writeIndex = 0
    private(set) var count = 0

    init(capacity: Int, repeating value: Element) {
        self.capacity = max(1, capacity)
        self.storage = Array(repeating: value, count: max(1, capacity))
    }

    mutating func append(_ value: Element) {
        storage[writeIndex] = value
        writeIndex = (writeIndex + 1) % capacity
        count = min(count + 1, capacity)
    }

    /// In-order iteration (oldest → newest), allocation free.
    func forEachValue(_ body: (Element) -> Void) {
        guard count > 0 else { return }
        let start = count < capacity ? 0 : writeIndex
        for offset in 0..<count { body(storage[(start + offset) % capacity]) }
    }
}

extension RingBuffer where Element == Double {
    var average: Double {
        guard count > 0 else { return 0 }
        var sum = 0.0
        forEachValue { sum += $0 }
        return sum / Double(count)
    }

    var maximum: Double {
        var result = -Double.infinity
        forEachValue { result = Swift.max(result, $0) }
        return result.isFinite ? result : 0
    }

    /// Nearest-rank percentile. Sorts a scratch copy — 1 Hz snapshot path only.
    func percentile(_ p: Double) -> Double {
        guard count > 0 else { return 0 }
        var sorted: [Double] = []
        sorted.reserveCapacity(count)
        forEachValue { sorted.append($0) }
        sorted.sort()
        let rank = max(1, Int((min(max(p, 0), 1) * Double(count)).rounded(.up)))
        return sorted[min(rank, count) - 1]
    }
}

/// Main-actor profiler for frame pacing, CPU stages, GPU duration, memory and
/// device thermals. Recording is allocation free; aggregation runs on demand.
@MainActor
final class PerformanceProfiler {
    static let sampleCapacity = 120

    struct Metric: Codable, Sendable {
        var avg, p95, max: Double
    }

    struct Snapshot: Codable, Sendable {
        var sampleCount: Int
        var fps: Double
        var pacingTier, thermalState: String
        var appMemoryMB, metalAllocatedMB: Double
        var subprocessMemoryMB: [String: Double]
        var frameDeltaMs, animationMs, sceneBgMs, vrmDrawMs, vfxMs, postFxMs, totalEncodeMs, gpuDurationMs: Metric
        var capturedAt: Date
    }

    private let device: MTLDevice
    private var frameDeltaRing = RingBuffer<Double>(capacity: sampleCapacity, repeating: 0)
    private var animationRing = RingBuffer<Double>(capacity: sampleCapacity, repeating: 0)
    private var sceneBgRing = RingBuffer<Double>(capacity: sampleCapacity, repeating: 0)
    private var vrmDrawRing = RingBuffer<Double>(capacity: sampleCapacity, repeating: 0)
    private var vfxRing = RingBuffer<Double>(capacity: sampleCapacity, repeating: 0)
    private var postFxRing = RingBuffer<Double>(capacity: sampleCapacity, repeating: 0)
    private var totalEncodeRing = RingBuffer<Double>(capacity: sampleCapacity, repeating: 0)
    private var gpuRing = RingBuffer<Double>(capacity: sampleCapacity, repeating: 0)

    private(set) var currentFPS: Double = 0
    private(set) var pacingTierLabel = "unknown"
    private(set) var appMemoryMB = 0.0
    private(set) var metalAllocatedMB = 0.0
    private(set) var subprocessMemoryMB: [String: Double] = [:]
    private var subprocessPIDs: [String: Int32] = [:]
    private var lastHardwareSampleAt = Date.distantPast
    private var lastPeriodicLogAt: Date?

    init(device: MTLDevice) {
        self.device = device
    }

    /// Records one rendered frame. Call once per `draw(in:)`, allocation free.
    func recordFrame(
        frameDeltaMs: Double, animationMs: Double, sceneBgMs: Double,
        vrmDrawMs: Double, vfxMs: Double, postFxMs: Double,
        totalEncodeMs: Double, pacingTier: String, subprocessPIDs: [String: Int32]
    ) {
        frameDeltaRing.append(frameDeltaMs)
        animationRing.append(animationMs)
        sceneBgRing.append(sceneBgMs)
        vrmDrawRing.append(vrmDrawMs)
        vfxRing.append(vfxMs)
        postFxRing.append(postFxMs)
        totalEncodeRing.append(totalEncodeMs)
        pacingTierLabel = pacingTier
        if frameDeltaMs > 0 {
            let instant = 1000.0 / frameDeltaMs
            currentFPS = currentFPS == 0 ? instant : currentFPS + (instant - currentFPS) * 0.15
        }
        refreshHardwareCountersIfDue(pids: subprocessPIDs)
    }

    /// Metal GPU duration from the command buffer's `GPUStartTime`/`GPUEndTime`.
    func recordGPUSample(durationMs: Double) {
        gpuRing.append(durationMs)
    }

    func snapshot() -> Snapshot {
        refreshHardwareCountersIfDue(pids: subprocessPIDs)
        return Snapshot(
            sampleCount: frameDeltaRing.count, fps: currentFPS,
            pacingTier: pacingTierLabel, thermalState: Self.thermalStateLabel(),
            appMemoryMB: appMemoryMB, metalAllocatedMB: metalAllocatedMB,
            subprocessMemoryMB: subprocessMemoryMB,
            frameDeltaMs: Self.metric(frameDeltaRing), animationMs: Self.metric(animationRing),
            sceneBgMs: Self.metric(sceneBgRing), vrmDrawMs: Self.metric(vrmDrawRing),
            vfxMs: Self.metric(vfxRing), postFxMs: Self.metric(postFxRing),
            totalEncodeMs: Self.metric(totalEncodeRing), gpuDurationMs: Self.metric(gpuRing),
            capturedAt: Date()
        )
    }

    /// JSON-ready payload for `GET /perf`.
    func jsonPayload() -> [String: Any] {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(snapshot()),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return [:] }
        return object
    }

    /// Compact monospaced table for the floating 1 Hz monitor panel.
    func formattedHUDText() -> String {
        let s = snapshot()
        let rule = String(repeating: "─", count: 34)
        let stages: [(String, Metric)] = [
            ("anim", s.animationMs), ("scene", s.sceneBgMs), ("vrm", s.vrmDrawMs),
            ("vfx", s.vfxMs), ("post", s.postFxMs), ("encode", s.totalEncodeMs),
            ("frame", s.frameDeltaMs), ("gpu", s.gpuDurationMs),
        ]
        var lines = [
            "AlicePet · 性能监控 Perf",
            String(format: "FPS %5.1f  tier %@", s.fps, s.pacingTier),
            "thermal \(s.thermalState)  samples \(s.sampleCount)/\(Self.sampleCapacity)",
            rule,
            Self.pad("stage", 9, left: false) + Self.pad("avg", 7, left: true)
                + Self.pad("p95", 7, left: true) + Self.pad("max", 7, left: true),
        ]
        lines += stages.map { Self.row($0.0, $0.1) }
        lines.append(rule)
        lines.append(String(format: "mem app %.1f MB · metal %.1f MB", s.appMemoryMB, s.metalAllocatedMB))
        if s.subprocessMemoryMB.isEmpty {
            lines.append("sub —")
        } else {
            let parts = s.subprocessMemoryMB.keys.sorted().compactMap { key in
                s.subprocessMemoryMB[key].map { String(format: "%@ %.1f MB", key, $0) }
            }
            lines.append("sub " + parts.joined(separator: " · "))
        }
        return lines.joined(separator: "\n")
    }

    /// Emits one compact `[Perf]` log line every 30 s (no-op otherwise).
    func maybeEmitPeriodicLog(pose: String, props: String, motion: String, vmc: String) {
        let now = Date()
        if let lastPeriodicLogAt, now.timeIntervalSince(lastPeriodicLogAt) < 30 { return }
        lastPeriodicLogAt = now
        let s = snapshot()
        let sub = s.subprocessMemoryMB.sorted { $0.key < $1.key }
            .map { String(format: "%@:%.1f", $0.key, $0.value) }.joined(separator: ",")
        AppLogger.shared.info("Perf", String(
            format: "fps=%.1f pacing=%@ thermal=%@ anim=%.2f scene=%.2f vrm=%.2f vfx=%.2f post=%.2f encode=%.2f gpuP95=%.2f appMB=%.1f metalMB=%.1f pose=%@ props=%@ motion=%@ vmc=%@ sub=%@",
            s.fps, s.pacingTier, s.thermalState, s.animationMs.avg, s.sceneBgMs.avg,
            s.vrmDrawMs.avg, s.vfxMs.avg, s.postFxMs.avg, s.totalEncodeMs.avg,
            s.gpuDurationMs.p95, s.appMemoryMB, s.metalAllocatedMB,
            pose, props, motion, vmc, sub.isEmpty ? "none" : sub
        ))
    }

    /// All hardware counters are refreshed at most once per second.
    private func refreshHardwareCountersIfDue(pids: [String: Int32]) {
        let now = Date()
        guard now.timeIntervalSince(lastHardwareSampleAt) >= 1 else { return }
        lastHardwareSampleAt = now
        subprocessPIDs = pids
        appMemoryMB = Self.appFootprintMB()
        metalAllocatedMB = Double(device.currentAllocatedSize) / 1048576.0
        subprocessMemoryMB = pids.reduce(into: [:]) { result, entry in
            if entry.value > 0, let mb = Self.residentMemoryMB(pid: entry.value) {
                result[entry.key] = mb
            }
        }
    }

    private static func thermalStateLabel() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    private static func appFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
        )
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Double(info.phys_footprint) / 1048576.0 : 0
    }

    private static func residentMemoryMB(pid: Int32) -> Double? {
        guard pid > 0 else { return nil }
        var info = proc_taskinfo()
        let size = Int32(MemoryLayout<proc_taskinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &info, size) == size else { return nil }
        return Double(info.pti_resident_size) / 1048576.0
    }

    private static func metric(_ ring: RingBuffer<Double>) -> Metric {
        Metric(avg: ring.average, p95: ring.percentile(0.95), max: ring.maximum)
    }

    private static func row(_ label: String, _ m: Metric) -> String {
        pad(label, 9, left: false) + String(format: "%7.2f%7.2f%7.2f", m.avg, m.p95, m.max)
    }

    private static func pad(_ text: String, _ width: Int, left: Bool) -> String {
        let padding = String(repeating: " ", count: max(0, width - text.count))
        return left ? padding + text : text + padding
    }
}

@preconcurrency import AVFoundation
import Foundation
import QuartzCore
import Vision
import simd

/// Pure Apple-native (`AVFoundation` + `Vision`) webcam head-position tracker for ParaPeek-style
/// naked-eye 3D window parallax (0 Python, 0 model downloads, default OFF = 0 camera/CPU usage).
@MainActor
final class HeadParallaxTracker {
    private final class CaptureWorker: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
        let queue = DispatchQueue(label: "com.alicepet.headparallax.vision", qos: .userInteractive)
        var session: AVCaptureSession?
        var isBusy: Bool = false
        var lastProcessedTime: CFAbsoluteTime = 0
        let minInterval: CFTimeInterval = 1.0 / 20.0 // 20 Hz Vision cadence (<2% CPU on M1)
        let onFaceSample: @Sendable (SIMD3<Float>) -> Void

        init(onFaceSample: @escaping @Sendable (SIMD3<Float>) -> Void) {
            self.onFaceSample = onFaceSample
            super.init()
        }

        func start(cameraUniqueID: String?) -> Result<String, Error> {
            let session = AVCaptureSession()
            session.sessionPreset = .vga640x480

            let device: AVCaptureDevice?
            if let uid = cameraUniqueID, !uid.isEmpty, let specific = AVCaptureDevice(uniqueID: uid) {
                device = specific
            } else {
                device = AVCaptureDevice.default(for: .video)
            }
            guard let captureDevice = device else {
                return .failure(NSError(
                    domain: "AlicePet.HeadParallax",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "未检测到可用摄像头"]
                ))
            }

            do {
                let input = try AVCaptureDeviceInput(device: captureDevice)
                guard session.canAddInput(input) else {
                    return .failure(NSError(
                        domain: "AlicePet.HeadParallax",
                        code: 2,
                        userInfo: [NSLocalizedDescriptionKey: "无法绑定摄像头输入流"]
                    ))
                }
                session.addInput(input)

                let output = AVCaptureVideoDataOutput()
                output.alwaysDiscardsLateVideoFrames = true
                output.videoSettings = [
                    kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
                ]
                output.setSampleBufferDelegate(self, queue: queue)
                guard session.canAddOutput(output) else {
                    return .failure(NSError(
                        domain: "AlicePet.HeadParallax",
                        code: 3,
                        userInfo: [NSLocalizedDescriptionKey: "无法创建摄像头视频输出"]
                    ))
                }
                session.addOutput(output)

                self.session = session
                session.startRunning()
                return .success(captureDevice.localizedName)
            } catch {
                return .failure(error)
            }
        }

        func stop() {
            queue.async { [self] in
                self.session?.stopRunning()
                self.session = nil
            }
        }

        func captureOutput(
            _ output: AVCaptureOutput,
            didOutput sampleBuffer: CMSampleBuffer,
            from connection: AVCaptureConnection
        ) {
            let now = CFAbsoluteTimeGetCurrent()
            guard !isBusy, (now - lastProcessedTime) >= minInterval,
                  let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
                return
            }
            isBusy = true
            lastProcessedTime = now
            defer { isBusy = false }

            let request = VNDetectFaceRectanglesRequest()
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
            do {
                try handler.perform([request])
            } catch {
                return
            }

            guard let faces = request.results, !faces.isEmpty else { return }
            // Pick largest foreground face (the user sitting in front of the display)
            guard let face = faces.max(by: {
                ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height)
            }) else { return }

            let box = face.boundingBox // Vision normalized [0..1], origin bottom-left
            // Mirror X so moving head right shifts viewer right in natural mirror perspective
            let nx = Float(0.5 - box.midX) * 2.0 // [-1, +1]
            let ny = Float(box.midY - 0.5) * 2.0 // [-1, +1]
            let faceSize = Float(sqrt(max(box.width * box.height, 1e-4)))
            onFaceSample(SIMD3<Float>(nx, ny, faceSize))
        }
    }

    private var worker: CaptureWorker?
    private var neutralFace: SIMD3<Float>?
    private var calibrationSamples: Int = 0
    private var rawTarget: SIMD3<Float> = .zero
    private var lastSampleTime: TimeInterval = 0

    /// Smoothed normalized viewer head offset: `x` right, `y` up, `z` closer (`[-1, 1]`).
    private(set) var smoothedOffset: SIMD3<Float> = .zero
    private(set) var isRunning: Bool = false
    private(set) var activeCameraName: String?

    var onStateChanged: (() -> Void)?
    var onError: ((String) -> Void)?

    var hasFreshFace: Bool {
        isRunning && (CACurrentMediaTime() - lastSampleTime) < 1.0
    }

    @discardableResult
    func start(cameraUniqueID: String? = nil) -> Bool {
        guard !isRunning else { return true }

        let auth = AVCaptureDevice.authorizationStatus(for: .video)
        if auth == .denied || auth == .restricted {
            let msg = "未获得摄像头权限：请在「系统设置 → 隐私与安全性 → 摄像头」允许 AlicePet 访问摄像头。"
            AppLogger.shared.error("Parallax", msg)
            onError?(msg)
            return false
        }
        if auth == .notDetermined {
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if granted {
                        _ = self.start(cameraUniqueID: cameraUniqueID)
                    } else {
                        self.onError?("摄像头权限被拒绝，无法开启裸眼 3D 视差。")
                    }
                }
            }
            return false
        }

        neutralFace = nil
        calibrationSamples = 0
        rawTarget = .zero
        smoothedOffset = .zero

        let worker = CaptureWorker { [weak self] sample in
            Task { @MainActor [weak self] in
                self?.ingestFaceSample(sample)
            }
        }
        switch worker.start(cameraUniqueID: cameraUniqueID) {
        case .success(let camName):
            self.worker = worker
            self.activeCameraName = camName
            self.isRunning = true
            AppLogger.shared.info("Parallax", "Started Apple Vision head-tracked 3D parallax (camera=\(camName))")
            onStateChanged?()
            return true
        case .failure(let error):
            AppLogger.shared.error("Parallax", "Failed to start head parallax: \(error.localizedDescription)")
            onError?(error.localizedDescription)
            return false
        }
    }

    func stop() {
        guard isRunning || worker != nil else { return }
        worker?.stop()
        worker = nil
        isRunning = false
        activeCameraName = nil
        neutralFace = nil
        calibrationSamples = 0
        rawTarget = .zero
        AppLogger.shared.info("Parallax", "Stopped head-tracked 3D parallax (camera released)")
        onStateChanged?()
    }

    func recenter() {
        neutralFace = nil
        calibrationSamples = 0
    }

    private func ingestFaceSample(_ sample: SIMD3<Float>) {
        guard isRunning else { return }
        lastSampleTime = CACurrentMediaTime()

        // Smoothly auto-calibrate neutral head posture over the first 8 detections (~0.4s)
        if calibrationSamples < 8 {
            if let prev = neutralFace {
                let alpha = 1.0 / Float(calibrationSamples + 1)
                neutralFace = simd_mix(prev, sample, SIMD3<Float>(repeating: alpha))
            } else {
                neutralFace = sample
            }
            calibrationSamples += 1
        }

        let base = neutralFace ?? SIMD3<Float>(0, 0, 0.24)
        let dx = max(-1.0, min(1.0, (sample.x - base.x) * 2.2))
        let dy = max(-1.0, min(1.0, (sample.y - base.y) * 2.4))
        let dz = max(-1.0, min(1.0, (sample.z - base.z) / max(base.z, 0.12) * 1.4))

        // Tiny deadzone to eliminate micro-jitter when user holds still
        rawTarget = SIMD3<Float>(
            abs(dx) < 0.03 ? 0 : dx,
            abs(dy) < 0.03 ? 0 : dy,
            abs(dz) < 0.05 ? 0 : dz
        )
    }

    /// Advances smooth exponential damping each render frame; decays cleanly to `.zero` when stopped.
    func step(dt: TimeInterval) -> SIMD3<Float> {
        let fdt = Float(max(0.001, min(dt, 0.05)))
        let target: SIMD3<Float> = hasFreshFace ? rawTarget : .zero
        let rate: Float = hasFreshFace ? 9.0 : 4.5
        let alpha = 1.0 - exp(-rate * fdt)
        smoothedOffset = simd_mix(smoothedOffset, target, SIMD3<Float>(repeating: alpha))
        if simd_length(smoothedOffset) < 1e-4 && !isRunning {
            smoothedOffset = .zero
        }
        return smoothedOffset
    }
}

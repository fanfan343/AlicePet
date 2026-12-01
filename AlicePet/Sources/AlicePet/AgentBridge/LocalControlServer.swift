import Foundation
import Network
import QuartzCore

/// Ultra-lightweight native macOS loopback HTTP JSON transport (`127.0.0.1:39550`) built on Apple's
/// `Network.framework` (zero third-party dependencies). Delegates all semantic body, emotion, and
/// spatial operations to `AvatarBodyFacade` with unified `[Control]` logging.
@MainActor
final class LocalControlServer {
    static let defaultPort: UInt16 = 39550

    private let queue = DispatchQueue(label: "com.alicepet.controlServer", qos: .userInitiated)
    private var listener: NWListener?
    private var facade: AvatarBodyFacade?
    private var onServerStateChanged: (() -> Void)?

    private(set) var port: UInt16 = defaultPort
    private(set) var isRunning: Bool = false

    func start(port: UInt16 = defaultPort, controller: PetController, appDelegate: AppDelegate) {
        let facade = AvatarBodyFacade(
            controller: controller,
            discoverScenes: { [weak appDelegate] in appDelegate?.discoverPictureWorldScenes() ?? [] },
            notifyUIChanged: { [weak appDelegate] in
                appDelegate?.updateStatusBarTitle()
                appDelegate?.refreshMenus()
            }
        )
        start(port: port, facade: facade) { [weak appDelegate] in
            appDelegate?.refreshMenus()
        }
    }

    func start(
        port: UInt16 = defaultPort,
        facade: AvatarBodyFacade,
        onStateChanged: (() -> Void)? = nil
    ) {
        stop()
        self.facade = facade
        self.onServerStateChanged = onStateChanged
        self.port = port

        do {
            let params = NWParameters.tcp
            params.allowLocalEndpointReuse = true
            params.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: NWEndpoint.Port(rawValue: port)!)
            let newListener = try NWListener(using: params)
            newListener.stateUpdateHandler = { [weak self] state in
                Task { @MainActor in
                    guard let self else { return }
                    switch state {
                    case .ready:
                        self.isRunning = true
                        AppLogger.shared.info("Control", "LocalControlServer listening on http://127.0.0.1:\(self.port)")
                        self.onServerStateChanged?()
                    case .failed(let err):
                        self.isRunning = false
                        AppLogger.shared.error("Control", "LocalControlServer failed: \(err)")
                    case .cancelled:
                        self.isRunning = false
                    default:
                        break
                    }
                }
            }
            newListener.newConnectionHandler = { [weak self] conn in
                self?.handleConnection(conn)
            }
            newListener.start(queue: queue)
            self.listener = newListener
        } catch {
            AppLogger.shared.error("Control", "Failed to start LocalControlServer on port \(port): \(error)")
        }
    }

    func stop() {
        listener?.cancel()
        listener = nil
        isRunning = false
    }

    // MARK: - HTTP/1.1 Loopback Framing

    private nonisolated func handleConnection(_ conn: NWConnection) {
        conn.start(queue: queue)
        receiveLoop(conn: conn, buffer: Data())
    }

    private nonisolated func receiveLoop(conn: NWConnection, buffer: Data) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self else { conn.cancel(); return }
            if let error {
                AppLogger.shared.debug("Control", "Connection receive error: \(error)")
                conn.cancel()
                return
            }
            var acc = buffer
            if let data { acc.append(data) }

            if let req = Self.parseHTTPRequest(acc) {
                Task { @MainActor in
                    let t0 = CACurrentMediaTime()
                    let (status, payload, summary) = await self.dispatch(method: req.method, path: req.path, body: req.body)
                    let ms = (CACurrentMediaTime() - t0) * 1000.0
                    AppLogger.shared.info("Control", String(format: "%@ %@ -> %d (%.1fms) %@", req.method, req.path, status, ms, summary))
                    Self.sendJSON(conn: conn, status: status, payload: payload)
                }
                return
            }

            if isComplete || acc.count > 2_000_000 {
                Self.sendJSON(conn: conn, status: 400, payload: ["ok": false, "error": "Malformed or oversized HTTP request"])
                return
            }
            self.receiveLoop(conn: conn, buffer: acc)
        }
    }

    private struct HTTPRequest {
        let method: String
        let path: String
        let body: Data
    }

    private nonisolated static func parseHTTPRequest(_ data: Data) -> HTTPRequest? {
        let sep = Data([0x0D, 0x0A, 0x0D, 0x0A])
        guard let headerRange = data.range(of: sep) else { return nil }
        guard let headerText = String(data: data[..<headerRange.lowerBound], encoding: .utf8) else { return nil }
        let lines = headerText.components(separatedBy: "\r\n")
        guard let first = lines.first else { return nil }
        let parts = first.split(separator: " ")
        guard parts.count >= 2 else { return nil }

        var contentLength = 0
        for line in lines.dropFirst() {
            if line.lowercased().hasPrefix("content-length:"),
               let val = Int(line.split(separator: ":", maxSplits: 1).last?.trimmingCharacters(in: .whitespaces) ?? "") {
                contentLength = max(0, val)
            }
        }
        let bodyStart = headerRange.upperBound
        guard data.count >= bodyStart + contentLength else { return nil }
        let body = data[bodyStart..<(bodyStart + contentLength)]
        let rawPath = String(parts[1]).split(separator: "?", maxSplits: 1).first.map(String.init) ?? String(parts[1])
        return HTTPRequest(method: String(parts[0]).uppercased(), path: rawPath, body: Data(body))
    }

    private nonisolated static func sendJSON(conn: NWConnection, status: Int, payload: [String: Any]) {
        let jsonData = (try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])) ?? Data("{}".utf8)
        let reason: String = switch status {
        case 200: "OK"
        case 400: "Bad Request"
        case 404: "Not Found"
        default: "Internal Server Error"
        }
        let header = "HTTP/1.1 \(status) \(reason)\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: \(jsonData.count)\r\nConnection: close\r\n\r\n"
        var response = Data(header.utf8)
        response.append(jsonData)
        conn.send(content: response, completion: .contentProcessed { _ in
            conn.cancel()
        })
    }

    // MARK: - Route Dispatcher

    private func dispatch(method: String, path: String, body: Data) async -> AvatarBodyFacade.CommandResponse {
        guard let facade else {
            return (500, ["ok": false, "error": "Facade unavailable"], "no_facade")
        }
        let json = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] ?? [:]

        switch (method, path) {
        case ("GET", "/health"):
            return (200, ["ok": true, "app": "AlicePet", "port": Int(port)], "ok")

        case ("GET", "/state"):
            return (200, facade.statePayload(), "mode=\(facade.isPictureWorldActive ? "picture_world" : "desktop_pet")")

        case ("GET", "/perf"):
            return (200, facade.performancePayload(), "ok")

        case ("POST", "/reload"):
            return facade.reloadRuntimeConfigs()

        case ("POST", "/observe"):
            return await facade.observe(outputPath: json["outputPath"] as? String)

        case ("POST", "/look"):
            return facade.applyLook(
                pose: json["pose"] as? String,
                hand: json["hand"] as? String,
                emotion: json["emotion"] as? String,
                intensity: (json["intensity"] as? NSNumber)?.floatValue ?? 0.7,
                expression: json["expression"] as? String
            )

        case ("POST", "/ardy"):
            return facade.controlArdy(
                action: (json["action"] as? String)?.lowercased() ?? "prompt",
                prompt: json["prompt"] as? String,
                cfg: (json["cfg"] as? NSNumber)?.doubleValue,
                lifecycle: json["lifecycle"] as? String,
                duration: (json["duration"] as? NSNumber)?.doubleValue
            )

        case ("POST", "/vfx"):
            return facade.controlVFX(
                action: (json["action"] as? String)?.lowercased() ?? "spawn",
                effect: json["effect"] as? String,
                anchor: json["anchor"] as? String,
                ttl: (json["ttl"] as? NSNumber)?.floatValue,
                scale: (json["scale"] as? NSNumber)?.floatValue,
                color: json["color"] as? String,
                intensity: (json["intensity"] as? NSNumber)?.floatValue
            )

        case ("POST", "/camera/focus"):
            let actionStr = (json["action"] as? String)?.lowercased() ?? "focus"
            return facade.controlCameraFocus(
                anchor: json["anchor"] as? String,
                distance: (json["distance"] as? NSNumber)?.floatValue,
                ttl: (json["ttl"] as? NSNumber)?.doubleValue,
                reset: actionStr == "reset" || actionStr == "release"
            )

        case ("POST", "/vrma"):
            return facade.controlVRMA(
                action: (json["action"] as? String)?.lowercased() ?? "play",
                path: json["path"] as? String,
                loop: (json["loop"] as? Bool) ?? false,
                speed: (json["speed"] as? NSNumber)?.floatValue ?? 1.0
            )

        case ("POST", "/scene/load"):
            return facade.loadScene(target: json["scene"] as? String)

        case ("POST", "/scene/exit"):
            return facade.exitScene()

        case ("POST", "/scene/walk-sit"):
            return facade.walkAndSit(anchorId: json["anchorId"] as? String)

        case ("POST", "/scene/stand-up"):
            return facade.standUp(stopArdy: (json["stopArdy"] as? Bool) ?? true)

        case ("POST", "/scene/anchors"):
            return facade.registerAnchors(rawItems: json["anchors"] as? [[String: Any]])

        default:
            return (404, ["ok": false, "error": "Unknown route \(method) \(path)"], "not_found")
        }
    }
}

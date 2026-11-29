import Foundation

/// Centralized, machine-independent path resolution for AlicePet.
/// Eliminates hardcoded user home paths by resolving relative to:
///   1. `ALICEPET_ROOT` environment variable (explicit override)
///   2. Parent directory of `AlicePet.app` (or executable's ancestor repo root during `swift run`)
///   3. Current working directory (and its parent)
///   4. `~/Library/Application Support/AlicePet` (user data fallback)
enum AppPaths {
    static var applicationSupportRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/AlicePet", isDirectory: true)
    }

    /// Discovers candidate workspace/repository root directories in priority order.
    static func workspaceCandidates() -> [URL] {
        let fm = FileManager.default
        var raw: [URL] = []

        if let envRoot = ProcessInfo.processInfo.environment["ALICEPET_ROOT"], !envRoot.isEmpty {
            raw.append(URL(fileURLWithPath: envRoot, isDirectory: true))
        }

        // Next to AlicePet.app (or walk up from .build/arm64-apple-macosx/release/AlicePet)
        let bundleParent = Bundle.main.bundleURL.deletingLastPathComponent()
        raw.append(bundleParent)
        var cursor = bundleParent
        for _ in 0..<5 {
            cursor = cursor.deletingLastPathComponent()
            if cursor.path != "/" {
                raw.append(cursor)
            }
        }

        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        raw.append(cwd)
        raw.append(cwd.deletingLastPathComponent())

        var unique: [URL] = []
        var seen: Set<String> = []
        for url in raw {
            let std = url.standardizedFileURL
            if seen.insert(std.path).inserted {
                unique.append(std)
            }
        }
        return unique
    }

    /// Returns the primary workspace root containing `scenes/`, `services/`, or `profiles/`.
    static func primaryWorkspaceRoot() -> URL {
        let fm = FileManager.default
        for root in workspaceCandidates() {
            if fm.fileExists(atPath: root.appendingPathComponent("scenes").path)
                || fm.fileExists(atPath: root.appendingPathComponent("services").path)
                || fm.fileExists(atPath: root.appendingPathComponent("profiles").path) {
                return root
            }
        }
        return Bundle.main.bundleURL.deletingLastPathComponent()
    }

    static func scenesDirectory() -> URL {
        let primary = primaryWorkspaceRoot().appendingPathComponent("scenes", isDirectory: true)
        if FileManager.default.fileExists(atPath: primary.path) {
            return primary
        }
        return applicationSupportRoot.appendingPathComponent("scenes", isDirectory: true)
    }

    static func sceneSearchDirectories() -> [URL] {
        var dirs = workspaceCandidates().map { $0.appendingPathComponent("scenes", isDirectory: true) }
        dirs.append(applicationSupportRoot.appendingPathComponent("scenes", isDirectory: true))
        return deduplicate(dirs)
    }

    static func serviceDirectory(named serviceName: String) -> URL? {
        let fm = FileManager.default
        for root in workspaceCandidates() {
            let candidate = root.appendingPathComponent("services/\(serviceName)", isDirectory: true)
            if fm.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        let appSup = applicationSupportRoot.appendingPathComponent("services/\(serviceName)", isDirectory: true)
        return fm.fileExists(atPath: appSup.path) ? appSup : nil
    }

    static func coreMLModelSearchDirectories() -> [URL] {
        var dirs: [URL] = [
            applicationSupportRoot.appendingPathComponent("coreml_models", isDirectory: true),
        ]
        for root in workspaceCandidates() {
            dirs.append(root.appendingPathComponent("services/scene/coreml_models", isDirectory: true))
            dirs.append(root.appendingPathComponent("scenes/_test/_compare_dp2/coreml_models", isDirectory: true))
        }
        return deduplicate(dirs)
    }

    /// Discovers a default VRM file anywhere in the workspace (`models/`, `降采样模型/`, `*.vrm`)
    /// without hardcoding any user-specific path or specific character name.
    static func discoverDefaultVRMURL() -> URL? {
        let fm = FileManager.default
        let subdirs = ["models", "降采样模型", "avatars", ""]
        for root in workspaceCandidates() {
            for sub in subdirs {
                let dir = sub.isEmpty ? root : root.appendingPathComponent(sub, isDirectory: true)
                guard let entries = try? fm.contentsOfDirectory(
                    at: dir,
                    includingPropertiesForKeys: nil,
                    options: [.skipsHiddenFiles]
                ) else { continue }
                let vrms = entries
                    .filter { $0.pathExtension.lowercased() == "vrm" }
                    .sorted { $0.lastPathComponent < $1.lastPathComponent }
                if let first = vrms.first {
                    return first
                }
            }
        }
        return nil
    }

    private static func deduplicate(_ urls: [URL]) -> [URL] {
        var out: [URL] = []
        var seen: Set<String> = []
        for u in urls {
            let std = u.standardizedFileURL
            if seen.insert(std.path).inserted {
                out.append(std)
            }
        }
        return out
    }
}

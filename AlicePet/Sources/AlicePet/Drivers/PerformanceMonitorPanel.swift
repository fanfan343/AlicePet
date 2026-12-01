import AppKit
import Foundation

/// Lightweight floating panel that mirrors the 1 Hz performance HUD.
///
/// The refresh timer only exists while the panel is on screen, so a closed
/// monitor costs literally zero CPU (no timer, no formatting).
@MainActor
final class PerformanceMonitorPanel: NSObject, NSWindowDelegate {
    private static let panelSize = NSSize(width: 360, height: 300)

    private let panel: NSPanel
    private let scrollView = NSScrollView()
    private let textView = NSTextView()
    private let provider: () -> String
    private let onVisibilityChanged: (() -> Void)?
    private var refreshTimer: Timer?

    init(provider: @escaping () -> String, onVisibilityChanged: (() -> Void)? = nil) {
        self.provider = provider
        self.onVisibilityChanged = onVisibilityChanged
        self.panel = NSPanel(
            contentRect: NSRect(origin: .zero, size: Self.panelSize),
            styleMask: [.nonactivatingPanel, .titled, .closable, .utilityWindow],
            backing: .buffered,
            defer: false
        )
        super.init()

        panel.title = "性能监控 Performance"
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.isReleasedWhenClosed = false
        panel.isMovableByWindowBackground = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.appearance = NSAppearance(named: .darkAqua)
        panel.delegate = self

        buildContent()
        placeAtTopRight()
    }

    var isVisible: Bool {
        panel.isVisible
    }

    func toggle() {
        if panel.isVisible {
            close()
        } else {
            show()
        }
    }

    func show() {
        let wasVisible = panel.isVisible
        refreshText()
        panel.orderFrontRegardless()
        startTimer()
        if !wasVisible {
            onVisibilityChanged?()
        }
    }

    func close() {
        guard panel.isVisible else { return }
        // windowWillClose performs timer teardown + visibility callback.
        panel.close()
    }

    // MARK: - NSWindowDelegate

    func windowWillClose(_ notification: Notification) {
        stopTimer()
        onVisibilityChanged?()
    }

    // MARK: - UI

    private func buildContent() {
        let effect = NSVisualEffectView(frame: NSRect(origin: .zero, size: Self.panelSize))
        effect.material = .hudWindow
        effect.blendingMode = .behindWindow
        effect.state = .active
        effect.autoresizingMask = [.width, .height]
        panel.contentView = effect

        let inset: CGFloat = 8
        scrollView.frame = effect.bounds.insetBy(dx: inset, dy: inset)
        scrollView.autoresizingMask = [.width, .height]
        scrollView.drawsBackground = false
        scrollView.hasVerticalScroller = true
        scrollView.autohidesScrollers = true
        scrollView.borderType = .noBorder

        textView.frame = NSRect(origin: .zero, size: scrollView.contentSize)
        textView.isEditable = false
        textView.isSelectable = false
        textView.drawsBackground = false
        textView.textColor = .labelColor
        textView.font = .monospacedSystemFont(ofSize: 11.5, weight: .regular)
        textView.textContainerInset = NSSize(width: 8, height: 6)
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.minSize = NSSize(width: 0, height: 0)
        textView.maxSize = NSSize(
            width: CGFloat.greatestFiniteMagnitude,
            height: CGFloat.greatestFiniteMagnitude
        )
        textView.textContainer?.widthTracksTextView = true
        textView.textContainer?.containerSize = NSSize(
            width: scrollView.contentSize.width,
            height: .greatestFiniteMagnitude
        )

        scrollView.documentView = textView
        effect.addSubview(scrollView)
    }

    private func placeAtTopRight() {
        guard let visibleFrame = NSScreen.main?.visibleFrame else {
            panel.center()
            return
        }
        let origin = NSPoint(
            x: visibleFrame.maxX - Self.panelSize.width - 24,
            y: visibleFrame.maxY - Self.panelSize.height - 24
        )
        panel.setFrameOrigin(origin)
    }

    // MARK: - Refresh (only alive while visible)

    private func refreshText() {
        textView.string = provider()
    }

    private func startTimer() {
        guard refreshTimer == nil else { return }
        let timer = Timer(timeInterval: 1.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleRefreshTick()
            }
        }
        timer.tolerance = 0.15
        RunLoop.main.add(timer, forMode: .common)
        refreshTimer = timer
    }

    private func stopTimer() {
        refreshTimer?.invalidate()
        refreshTimer = nil
    }

    private func handleRefreshTick() {
        guard panel.isVisible else {
            stopTimer()
            return
        }
        refreshText()
    }
}

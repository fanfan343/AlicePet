import AppKit

/// Repi-inspired soft glow frame drawn over the Metal view while the window is
/// being resized. Purely decorative: click-through and fully idle when hidden.
@MainActor
final class WindowGuideOverlayView: NSView {
    private enum Metrics {
        static let cornerRadius: CGFloat = 22
        static let inset: CGFloat = 6
        static let borderWidth: CGFloat = 2.5
        static let badgeHeight: CGFloat = 22
        static let badgePadding: CGFloat = 10
    }

    private let contentLayer = CALayer()
    private let glowLayer = CAShapeLayer()
    private let gradientLayer = CAGradientLayer()
    private let borderMaskLayer = CAShapeLayer()
    private let badgeLayer = CALayer()
    private let badgeTextLayer = CATextLayer()
    private var fadeOutTask: Task<Void, Never>?

    private let badgeFont = NSFont.monospacedSystemFont(ofSize: 10.5, weight: .semibold)
    private var badgeTextWidth: CGFloat = 0

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        configureLayers()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        configureLayers()
    }

    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    private func configureLayers() {
        wantsLayer = true
        layer?.masksToBounds = false
        alphaValue = 0

        contentLayer.frame = bounds
        contentLayer.opacity = 1
        contentLayer.masksToBounds = false

        glowLayer.fillColor = NSColor.clear.cgColor
        glowLayer.strokeColor = NSColor(srgbRed: 0.61, green: 0.71, blue: 1.00, alpha: 0.95).cgColor
        glowLayer.lineWidth = Metrics.borderWidth
        glowLayer.shadowColor = NSColor(srgbRed: 0.61, green: 0.71, blue: 1.00, alpha: 1.0).cgColor
        glowLayer.shadowOpacity = 0.75
        glowLayer.shadowRadius = 10
        glowLayer.shadowOffset = .zero

        gradientLayer.colors = [
            NSColor(srgbRed: 0.85, green: 0.91, blue: 1.00, alpha: 0.95).cgColor,
            NSColor(srgbRed: 0.61, green: 0.71, blue: 1.00, alpha: 0.95).cgColor,
            NSColor(srgbRed: 0.79, green: 0.66, blue: 1.00, alpha: 0.95).cgColor,
            NSColor(srgbRed: 0.96, green: 0.94, blue: 1.00, alpha: 0.95).cgColor,
        ]
        gradientLayer.locations = [0.0, 0.38, 0.72, 1.0]
        gradientLayer.startPoint = CGPoint(x: 0, y: 1)
        gradientLayer.endPoint = CGPoint(x: 1, y: 0)

        borderMaskLayer.fillColor = NSColor.clear.cgColor
        borderMaskLayer.strokeColor = NSColor.black.cgColor
        borderMaskLayer.lineWidth = Metrics.borderWidth
        gradientLayer.mask = borderMaskLayer

        // Translucent dark-lavender glass pill for the live size readout.
        badgeLayer.backgroundColor = NSColor(srgbRed: 0.118, green: 0.125, blue: 0.204, alpha: 0.58).cgColor
        badgeLayer.borderColor = NSColor.white.withAlphaComponent(0.10).cgColor
        badgeLayer.borderWidth = 0.5
        badgeLayer.cornerRadius = Metrics.badgeHeight * 0.5
        badgeLayer.cornerCurve = .continuous
        badgeLayer.opacity = 0

        badgeTextLayer.alignmentMode = .center
        badgeTextLayer.truncationMode = .none
        badgeTextLayer.isWrapped = false
        badgeLayer.addSublayer(badgeTextLayer)

        contentLayer.addSublayer(glowLayer)
        contentLayer.addSublayer(gradientLayer)
        contentLayer.addSublayer(badgeLayer)
        layer?.addSublayer(contentLayer)
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if contentLayer.superlayer == nil {
            layer?.addSublayer(contentLayer)
        }
        updateContentsScale()
        updateGeometry()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateContentsScale()
    }

    private func updateContentsScale() {
        let scale = window?.backingScaleFactor ?? 2.0
        badgeTextLayer.contentsScale = scale
        badgeLayer.contentsScale = scale
    }

    override func layout() {
        super.layout()
        updateGeometry()
    }

    private func updateGeometry() {
        guard bounds.width > 1, bounds.height > 1 else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)

        contentLayer.frame = bounds
        let borderRect = bounds.insetBy(dx: Metrics.inset, dy: Metrics.inset)
        let path = CGPath(
            roundedRect: borderRect,
            cornerWidth: Metrics.cornerRadius,
            cornerHeight: Metrics.cornerRadius,
            transform: nil
        )

        glowLayer.frame = bounds
        glowLayer.path = path

        borderMaskLayer.frame = bounds
        borderMaskLayer.path = path
        gradientLayer.frame = bounds

        let badgeWidth = badgeTextWidth + Metrics.badgePadding * 2
        let badgeY = Metrics.inset + 10
        badgeLayer.frame = CGRect(
            x: (bounds.width - badgeWidth) * 0.5,
            y: badgeY,
            width: badgeWidth,
            height: Metrics.badgeHeight
        )
        let lineHeight = ceil(badgeFont.ascender - badgeFont.descender) + 1
        badgeTextLayer.frame = CGRect(
            x: 0,
            y: (Metrics.badgeHeight - lineHeight) * 0.5,
            width: badgeWidth,
            height: lineHeight
        )

        CATransaction.commit()
    }

    // MARK: - Public API

    /// Flashes the guide for `holdSeconds`, then gently fades it away.
    func pulseGuide(sizeText: String?, holdSeconds: TimeInterval = 0.75) {
        fadeOutTask?.cancel()
        updateBadgeText(sizeText)
        updateGeometry()
        startBreathing()

        if alphaValue < 0.999 {
            NSAnimationContext.runAnimationGroup { context in
                context.duration = 0.14
                context.timingFunction = CAMediaTimingFunction(name: .easeOut)
                animator().alphaValue = 1
            }
        }

        let hold = max(0.05, holdSeconds)
        fadeOutTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(hold * 1_000_000_000))
            guard !Task.isCancelled, let self else { return }
            self.fadeOut()
        }
    }

    private func fadeOut() {
        guard alphaValue > 0.001 else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        contentLayer.removeAnimation(forKey: "breath")
        contentLayer.opacity = 1
        CATransaction.commit()

        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.38
            context.timingFunction = CAMediaTimingFunction(name: .easeIn)
            animator().alphaValue = 0
        }
    }

    private func updateBadgeText(_ text: String?) {
        guard let text, !text.isEmpty else {
            badgeLayer.opacity = 0
            return
        }
        let attributed = NSAttributedString(string: text, attributes: [
            .font: badgeFont,
            .foregroundColor: NSColor.white.withAlphaComponent(0.96),
        ])
        badgeTextLayer.string = attributed
        badgeTextWidth = ceil(attributed.size().width)
        badgeLayer.opacity = 1
        updateContentsScale()
    }

    private func startBreathing() {
        // Reuse the running shimmer so rapid resizes don't restart the phase.
        guard contentLayer.animation(forKey: "breath") == nil else { return }
        let breath = CABasicAnimation(keyPath: "opacity")
        breath.fromValue = 0.60
        breath.toValue = 0.98
        breath.duration = 1.1
        breath.autoreverses = true
        breath.repeatCount = .infinity
        breath.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        contentLayer.add(breath, forKey: "breath")
    }
}

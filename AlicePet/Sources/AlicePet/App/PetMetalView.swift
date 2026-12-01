import AppKit
import MetalKit
import UniformTypeIdentifiers

@MainActor
final class PetMetalView: MTKView {
    var onOrbitDrag: ((Float, Float) -> Void)?
    var onPanDrag: ((Float, Float) -> Void)?
    var onZoom: ((Float) -> Void)?
    var onDoubleClick: (() -> Void)?
    var onImageFileDropped: ((URL) -> Void)?
    var onWindowResizeScroll: ((Float) -> Void)?
    var onWindowDragged: ((Float, Float) -> Void)?
    var onSingleClick: ((NSPoint) -> Void)?
    var onHoverMoved: ((NSPoint) -> Void)?
    var onMediaFileDropped: ((URL) -> Void)?
    var onUserActivity: (() -> Void)?
    var contextMenuProvider: (() -> NSMenu)?

    override init(frame frameRect: CGRect, device: MTLDevice?) {
        super.init(frame: frameRect, device: device)
        registerForDraggedTypes([.fileURL])
    }

    required init(coder: NSCoder) {
        super.init(coder: coder)
        registerForDraggedTypes([.fileURL])
    }

    private static let droppedFileExtensions: Set<String> = [
        // Images -> picture world
        "png", "jpg", "jpeg", "webp", "heic", "tiff", "bmp",
        // Audio -> Audio2Face lip-sync
        "wav", "mp3", "m4a", "aac", "flac", "ogg",
        // Avatar / motion assets
        "vrm", "vrma",
    ]

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        droppedFileURL(from: sender) != nil ? .copy : []
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let url = droppedFileURL(from: sender) else { return false }
        if let onMediaFileDropped {
            onMediaFileDropped(url)
        } else {
            onImageFileDropped?(url)
        }
        return true
    }

    private func droppedFileURL(from info: NSDraggingInfo) -> URL? {
        guard let urls = info.draggingPasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]
        ) as? [URL] else { return nil }
        return urls.first { Self.droppedFileExtensions.contains($0.pathExtension.lowercased()) }
    }

    private enum DragMode {
        case none
        case windowMove
        case orbit
        case pan
    }

    private var dragMode: DragMode = .none
    private var lastWindowDragMouse: NSPoint = .zero
    private var leftDragAccumulated: CGFloat = 0
    private var rightDragAccumulated: CGFloat = 0
    private var cursorTrackingArea: NSTrackingArea?

    override var acceptsFirstResponder: Bool { true }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let cursorTrackingArea {
            removeTrackingArea(cursorTrackingArea)
        }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseMoved, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        cursorTrackingArea = area
    }

    override func mouseMoved(with event: NSEvent) {
        onHoverMoved?(convert(event.locationInWindow, from: nil))
    }

    override func mouseDown(with event: NSEvent) {
        onUserActivity?()
        leftDragAccumulated = 0
        if event.clickCount == 2 {
            onDoubleClick?()
            return
        }

        if event.modifierFlags.contains(.option) {
            dragMode = .orbit
            return
        }

        if event.modifierFlags.contains(.shift) {
            dragMode = .pan
            return
        }

        guard window != nil else { return }
        dragMode = .windowMove
        lastWindowDragMouse = NSEvent.mouseLocation
    }

    override func mouseDragged(with event: NSEvent) {
        onUserActivity?()
        switch dragMode {
        case .orbit:
            onOrbitDrag?(Float(event.deltaX), Float(event.deltaY))
        case .pan:
            onPanDrag?(Float(event.deltaX), Float(event.deltaY))
        case .windowMove:
            guard let window else { return }
            let currentMouse = NSEvent.mouseLocation
            let stepDx = currentMouse.x - lastWindowDragMouse.x
            let stepDy = currentMouse.y - lastWindowDragMouse.y
            lastWindowDragMouse = currentMouse
            guard abs(stepDx) > 0.001 || abs(stepDy) > 0.001 else { return }
            leftDragAccumulated += abs(stepDx) + abs(stepDy)
            let origin = window.frame.origin
            window.setFrameOrigin(NSPoint(x: origin.x + stepDx, y: origin.y + stepDy))
            onWindowDragged?(Float(stepDx), Float(stepDy))
        case .none:
            break
        }
    }

    override func mouseUp(with event: NSEvent) {
        let wasWindowMove = dragMode == .windowMove
        dragMode = .none
        if wasWindowMove, leftDragAccumulated < 4.0, event.clickCount == 1 {
            onSingleClick?(convert(event.locationInWindow, from: nil))
        }
        leftDragAccumulated = 0
    }

    // Middle mouse button (buttonNumber == 2) pans the canvas without moving the window
    override func otherMouseDown(with event: NSEvent) {
        onUserActivity?()
        if event.buttonNumber == 2 {
            dragMode = .pan
        }
    }

    override func otherMouseDragged(with event: NSEvent) {
        onUserActivity?()
        if event.buttonNumber == 2 || dragMode == .pan {
            onPanDrag?(Float(event.deltaX), Float(event.deltaY))
        }
    }

    override func otherMouseUp(with event: NSEvent) {
        if event.buttonNumber == 2 {
            dragMode = .none
        }
    }

    override func rightMouseDown(with event: NSEvent) {
        onUserActivity?()
        rightDragAccumulated = 0
    }

    override func rightMouseDragged(with event: NSEvent) {
        onUserActivity?()
        rightDragAccumulated += abs(event.deltaX) + abs(event.deltaY)
        onOrbitDrag?(Float(event.deltaX), Float(event.deltaY))
    }

    override func rightMouseUp(with event: NSEvent) {
        if rightDragAccumulated < 4.0, let menu = contextMenuProvider?() {
            NSMenu.popUpContextMenu(menu, with: event, for: self)
        }
    }

    override func scrollWheel(with event: NSEvent) {
        onUserActivity?()
        let delta = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY * 0.15 : event.scrollingDeltaY
        if event.modifierFlags.contains(.command) {
            onWindowResizeScroll?(Float(delta))
            return
        }
        onZoom?(Float(delta))
    }
}

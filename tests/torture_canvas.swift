import AppKit
import CoreGraphics
import Foundation

// Zero-AX Custom-Drawn Adversarial UI Torture App for mac-cua.
// Exposes ZERO Accessibility children inside the canvas (simulating WebGL/Canvas/Electron/Games),
// draws tiny 16x16pt unmarked targets, custom non-SF-Symbol icons + distractors, tiny 9pt OCR text,
// and a real drag-and-drop handle -> drop zone, logging ground-truth hit/miss telemetry to JSON.

let STATE_PATH = "/tmp/mac-cua-torture-state.json"

struct TargetBox {
    let id: String
    var rect: CGRect // view coordinates (flipped = top-left origin)
    var hits: Int = 0
}

final class TortureView: NSView {
    override var isFlipped: Bool { true }
    override func isAccessibilityElement() -> Bool { false }
    override func accessibilityChildren() -> [Any]? { [] }

    var relocated: Bool = false
    var targets: [TargetBox] = []
    var dragOrigin: CGPoint = CGPoint(x: 90, y: 390)
    var dragPos: CGPoint = CGPoint(x: 90, y: 390)
    var dropZone: CGRect = CGRect(x: 470, y: 368, width: 48, height: 48)
    var dragging: Bool = false
    var dragSuccessCount: Int = 0
    var lastClickPt: CGPoint? = nil
    var lastHitId: String = ""
    var clickLog: [[String: Any]] = []

    override init(frame: NSRect) {
        super.init(frame: frame)
        rebuildLayout(relocated: false)
    }
    required init?(coder: NSCoder) { fatalError() }

    func rebuildLayout(relocated reloc: Bool) {
        self.relocated = reloc
        if !reloc {
            targets = [
                TargetBox(id: "hex_bolt", rect: CGRect(x: 56, y: 64, width: 42, height: 42)),
                TargetBox(id: "distractor_red", rect: CGRect(x: 150, y: 64, width: 42, height: 42)),
                TargetBox(id: "distractor_green", rect: CGRect(x: 244, y: 64, width: 42, height: 42)),
                TargetBox(id: "distractor_blue", rect: CGRect(x: 338, y: 64, width: 42, height: 42)),
                TargetBox(id: "distractor_orange", rect: CGRect(x: 432, y: 64, width: 42, height: 42)),
                TargetBox(id: "tiny_16pt", rect: CGRect(x: 530, y: 185, width: 16, height: 16)),
                TargetBox(id: "mid_24pt", rect: CGRect(x: 180, y: 245, width: 24, height: 24)),
            ]
        } else {
            // Relocate hex_bolt to completely different corner + different background tile!
            targets = [
                TargetBox(id: "distractor_red", rect: CGRect(x: 56, y: 64, width: 42, height: 42)),
                TargetBox(id: "distractor_green", rect: CGRect(x: 150, y: 64, width: 42, height: 42)),
                TargetBox(id: "distractor_blue", rect: CGRect(x: 244, y: 64, width: 42, height: 42)),
                TargetBox(id: "distractor_orange", rect: CGRect(x: 338, y: 64, width: 42, height: 42)),
                TargetBox(id: "hex_bolt", rect: CGRect(x: 515, y: 240, width: 42, height: 42)),
                TargetBox(id: "tiny_16pt", rect: CGRect(x: 92, y: 260, width: 16, height: 16)),
                TargetBox(id: "mid_24pt", rect: CGRect(x: 360, y: 195, width: 24, height: 24)),
            ]
        }
        needsDisplay = true
        writeState()
    }

    func screenRectFor(_ viewRect: CGRect) -> CGRect {
        guard let win = self.window, let scr = NSScreen.screens.first else { return .zero }
        let mainH = scr.frame.height
        // Convert flipped view rect -> window -> AppKit screen -> CG top-left screen
        let winRect = convert(viewRect, to: nil)
        let scrRect = win.convertToScreen(winRect)
        return CGRect(
            x: scrRect.origin.x,
            y: mainH - scrRect.origin.y - scrRect.height,
            width: scrRect.width,
            height: scrRect.height
        )
    }

    func writeState() {
        var tMap: [String: Any] = [:]
        for t in targets {
            let sr = screenRectFor(t.rect)
            tMap[t.id] = [
                "x": Int(round(sr.origin.x)), "y": Int(round(sr.origin.y)),
                "w": Int(round(sr.width)), "h": Int(round(sr.height)),
                "cx": Int(round(sr.midX)), "cy": Int(round(sr.midY)),
                "hits": t.hits,
            ]
        }
        let dragSR = screenRectFor(CGRect(x: dragPos.x - 18, y: dragPos.y - 18, width: 36, height: 36))
        let dropSR = screenRectFor(dropZone)
        let winSR = screenRectFor(bounds)
        let payload: [String: Any] = [
            "relocated": relocated,
            "window": ["x": Int(round(winSR.origin.x)), "y": Int(round(winSR.origin.y)), "w": Int(round(winSR.width)), "h": Int(round(winSR.height))],
            "targets": tMap,
            "drag_handle": ["cx": Int(round(dragSR.midX)), "cy": Int(round(dragSR.midY))],
            "drop_zone": ["cx": Int(round(dropSR.midX)), "cy": Int(round(dropSR.midY)), "w": Int(round(dropSR.width)), "h": Int(round(dropSR.height))],
            "drag_success_count": dragSuccessCount,
            "last_hit": lastHitId,
            "clicks": clickLog,
        ]
        if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted]) {
            try? data.write(to: URL(fileURLWithPath: STATE_PATH))
        }
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        // Dark slate background
        ctx.setFillColor(NSColor(calibratedRed: 0.08, green: 0.10, blue: 0.14, alpha: 1).cgColor)
        ctx.fill(bounds)

        // When relocated, place a contrasting teal panel behind hex_bolt to test background invariance!
        if relocated {
            ctx.setFillColor(NSColor(calibratedRed: 0.07, green: 0.24, blue: 0.28, alpha: 1).cgColor)
            ctx.fill(CGRect(x: 480, y: 215, width: 120, height: 95))
        }

        // Dense tiny 9pt OCR challenge strings (no AX!)
        let tinyAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 9.0, weight: .medium),
            .foregroundColor: NSColor(calibratedRed: 0.85, green: 0.90, blue: 0.98, alpha: 1),
        ]
        ("AUTH_TOKEN_X9Q4" as NSString).draw(at: NSPoint(x: 42, y: 152), withAttributes: tinyAttrs)
        ("0xDEADBEEF" as NSString).draw(at: NSPoint(x: 210, y: 152), withAttributes: tinyAttrs)
        ("DEPLOY_PROD_V2" as NSString).draw(at: NSPoint(x: 350, y: 152), withAttributes: tinyAttrs)

        // Draw custom geometric icons & tiny unmarked buttons
        for t in targets {
            let r = t.rect
            let hitFlash = (t.hits > 0)
            switch t.id {
            case "hex_bolt":
                // Distinct purple hexagon + bright yellow lightning bolt (NOT in SF Symbols!)
                ctx.saveGState()
                let bg = hitFlash
                    ? NSColor(calibratedRed: 0.15, green: 0.72, blue: 0.35, alpha: 1)
                    : NSColor(calibratedRed: 0.45, green: 0.20, blue: 0.85, alpha: 1)
                ctx.setFillColor(bg.cgColor)
                let hex = CGMutablePath()
                let cx = r.midX, cy = r.midY, rad = r.width * 0.48
                for i in 0..<6 {
                    let a = CGFloat(i) * .pi / 3.0 - .pi / 6.0
                    let p = CGPoint(x: cx + cos(a) * rad, y: cy + sin(a) * rad)
                    if i == 0 { hex.move(to: p) } else { hex.addLine(to: p) }
                }
                hex.closeSubpath()
                ctx.addPath(hex); ctx.fillPath()
                // Yellow bolt
                ctx.setFillColor(NSColor(calibratedRed: 1.0, green: 0.88, blue: 0.15, alpha: 1).cgColor)
                let bolt = CGMutablePath()
                bolt.move(to: CGPoint(x: cx + 2, y: cy - 12))
                bolt.addLine(to: CGPoint(x: cx - 7, y: cy + 1))
                bolt.addLine(to: CGPoint(x: cx - 1, y: cy + 1))
                bolt.addLine(to: CGPoint(x: cx - 3, y: cy + 12))
                bolt.addLine(to: CGPoint(x: cx + 8, y: cy - 2))
                bolt.addLine(to: CGPoint(x: cx + 1, y: cy - 2))
                bolt.closeSubpath()
                ctx.addPath(bolt); ctx.fillPath()
                ctx.restoreGState()

            case "distractor_red":
                ctx.setFillColor(NSColor(calibratedRed: 0.82, green: 0.20, blue: 0.25, alpha: 1).cgColor)
                ctx.fillEllipse(in: r)
                ctx.setStrokeColor(NSColor.white.cgColor); ctx.setLineWidth(3)
                ctx.move(to: CGPoint(x: r.minX + 11, y: r.minY + 11)); ctx.addLine(to: CGPoint(x: r.maxX - 11, y: r.maxY - 11))
                ctx.move(to: CGPoint(x: r.maxX - 11, y: r.minY + 11)); ctx.addLine(to: CGPoint(x: r.minX + 11, y: r.maxY - 11))
                ctx.strokePath()

            case "distractor_green":
                ctx.setFillColor(NSColor(calibratedRed: 0.12, green: 0.65, blue: 0.40, alpha: 1).cgColor)
                let tri = CGMutablePath()
                tri.move(to: CGPoint(x: r.midX, y: r.minY + 2))
                tri.addLine(to: CGPoint(x: r.maxX - 2, y: r.maxY - 3))
                tri.addLine(to: CGPoint(x: r.minX + 2, y: r.maxY - 3))
                tri.closeSubpath()
                ctx.addPath(tri); ctx.fillPath()

            case "distractor_blue":
                ctx.setFillColor(NSColor(calibratedRed: 0.16, green: 0.45, blue: 0.88, alpha: 1).cgColor)
                ctx.fill(r)
                ctx.setStrokeColor(NSColor.white.cgColor); ctx.setLineWidth(3)
                ctx.strokeEllipse(in: r.insetBy(dx: 9, dy: 9))

            case "distractor_orange":
                ctx.setFillColor(NSColor(calibratedRed: 0.92, green: 0.48, blue: 0.10, alpha: 1).cgColor)
                let dia = CGMutablePath()
                dia.move(to: CGPoint(x: r.midX, y: r.minY))
                dia.addLine(to: CGPoint(x: r.maxX, y: r.midY))
                dia.addLine(to: CGPoint(x: r.midX, y: r.maxY))
                dia.addLine(to: CGPoint(x: r.minX, y: r.midY))
                dia.closeSubpath()
                ctx.addPath(dia); ctx.fillPath()

            default:
                // Tiny unmarked button (16x16pt or 24x24pt) — flashes bright lime + banner on hit
                let c = hitFlash
                    ? NSColor(calibratedRed: 0.20, green: 0.95, blue: 0.45, alpha: 1)
                    : NSColor(calibratedRed: 0.95, green: 0.28, blue: 0.55, alpha: 1)
                ctx.setFillColor(c.cgColor)
                ctx.fill(r)
                ctx.setStrokeColor(NSColor.white.cgColor); ctx.setLineWidth(1.5)
                ctx.stroke(r)
            }
        }

        // Visual feedback banner on hit so screen delta is unmistakably visible
        if !lastHitId.isEmpty {
            ctx.setFillColor(NSColor(calibratedRed: 0.08, green: 0.52, blue: 0.28, alpha: 1).cgColor)
            ctx.fill(CGRect(x: 42, y: 310, width: 556, height: 34))
            let bAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedSystemFont(ofSize: 13.0, weight: .bold),
                .foregroundColor: NSColor.white,
            ]
            ("HIT: \(lastHitId) (total clicks=\(clickLog.count), drags=\(dragSuccessCount))" as NSString)
                .draw(at: NSPoint(x: 56, y: 319), withAttributes: bAttrs)
        }

        // Drag-and-drop drop zone
        ctx.saveGState()
        ctx.setFillColor(
            (dragSuccessCount > 0
                ? NSColor(calibratedRed: 0.10, green: 0.65, blue: 0.35, alpha: 0.45)
                : NSColor(calibratedRed: 0.18, green: 0.22, blue: 0.30, alpha: 1)).cgColor
        )
        ctx.fill(dropZone)
        ctx.setStrokeColor(NSColor(calibratedRed: 0.22, green: 0.82, blue: 0.96, alpha: 1).cgColor)
        ctx.setLineWidth(2)
        ctx.setLineDash(phase: 0, lengths: [5, 3])
        ctx.stroke(dropZone)
        ctx.restoreGState()

        // Draggable handle
        let hr = CGRect(x: dragPos.x - 18, y: dragPos.y - 18, width: 36, height: 36)
        ctx.setFillColor(NSColor(calibratedRed: 0.15, green: 0.78, blue: 0.92, alpha: 1).cgColor)
        ctx.fill(hr)
        ctx.setStrokeColor(NSColor.white.cgColor); ctx.setLineWidth(2)
        ctx.stroke(hr)
    }

    override func mouseDown(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        lastClickPt = p
        let hr = CGRect(x: dragPos.x - 20, y: dragPos.y - 20, width: 40, height: 40)
        if hr.contains(p) {
            dragging = true
        }
        var hit = "miss"
        for i in 0..<targets.count {
            if targets[i].rect.contains(p) {
                targets[i].hits += 1
                hit = targets[i].id
                lastHitId = "\(hit)#\(targets[i].hits)"
                break
            }
        }
        clickLog.append(["x": Int(round(p.x)), "y": Int(round(p.y)), "hit": hit])
        needsDisplay = true
        writeState()
    }

    override func mouseDragged(with event: NSEvent) {
        guard dragging else { return }
        dragPos = convert(event.locationInWindow, from: nil)
        needsDisplay = true
    }

    override func mouseUp(with event: NSEvent) {
        guard dragging else { return }
        dragging = false
        let p = convert(event.locationInWindow, from: nil)
        dragPos = p
        if dropZone.contains(p) {
            dragSuccessCount += 1
            lastHitId = "drag_drop#\(dragSuccessCount)"
        }
        needsDisplay = true
        writeState()
    }
}

let args = CommandLine.arguments
var winX: CGFloat = 520, winY: CGFloat = 280
if let i = args.firstIndex(of: "--x"), i + 1 < args.count, let v = Double(args[i + 1]) { winX = CGFloat(v) }
if let i = args.firstIndex(of: "--y"), i + 1 < args.count, let v = Double(args[i + 1]) { winY = CGFloat(v) }

let app = NSApplication.shared
app.setActivationPolicy(.regular)

let scrH = NSScreen.screens.first?.frame.height ?? 1080
let appKitY = scrH - winY - 460
let win = NSWindow(
    contentRect: NSRect(x: winX, y: appKitY, width: 640, height: 460),
    styleMask: [.titled, .closable],
    backing: .buffered,
    defer: false
)
win.title = "MacCUA-TortureCanvas"
win.level = .floating
let view = TortureView(frame: NSRect(x: 0, y: 0, width: 640, height: 460))
win.contentView = view
win.makeKeyAndOrderFront(nil)
app.activate(ignoringOtherApps: true)

// SIGUSR1 toggles relocated layout; SIGUSR2 moves the whole window for ML generalization testing!
signal(SIGUSR1, SIG_IGN)
let sig1 = DispatchSource.makeSignalSource(signal: SIGUSR1, queue: .main)
sig1.setEventHandler { view.rebuildLayout(relocated: !view.relocated) }
sig1.resume()

signal(SIGUSR2, SIG_IGN)
var moveStep = 0
let sig2 = DispatchSource.makeSignalSource(signal: SIGUSR2, queue: .main)
sig2.setEventHandler {
    moveStep += 1
    let offsets: [(CGFloat, CGFloat)] = [(620, 320), (360, 210), (740, 240)]
    let (nx, ny) = offsets[moveStep % offsets.count]
    win.setFrameOrigin(NSPoint(x: nx, y: scrH - ny - 460))
    view.writeState()
}
sig2.resume()

DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { view.writeState() }
app.run()

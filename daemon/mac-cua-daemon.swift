import Accelerate
import AppKit
import ApplicationServices
import CoreGraphics
import CoreImage
import CoreMedia
import CoreML
import Darwin
import Foundation
import Metal
import ScreenCaptureKit
import VideoToolbox
import Vision

// ============================================================================
// mac-cua-daemon: Persistent Apple Silicon ANE-Fuse Computer-Use Daemon
//
// Unix-socket newline-delimited JSON-RPC 2.0 server keeping OmniParserDetector
// (W8A16 ANE) and SigLIP2-Base (FP16 ANE + Visual/Text prototypes) warm in
// memory, paired with zero-disk ScreenCaptureKit, Apple Vision OCR, AXUIElement,
// per-crop perceptual hash caching, semantic state-delta detection, and full
// live CGEvent/AX actuation (click/hold/drag/scroll/type/key_down/batch).
// ============================================================================

let DEFAULT_SOCKET = ProcessInfo.processInfo.environment["MAC_CUA_SOCKET"] ?? "/tmp/mac-cua.sock"
let MODELS_DIR: String = {
    if let envDir = ProcessInfo.processInfo.environment["MAC_CUA_MODELS_DIR"], !envDir.isEmpty {
        return envDir
    }
    let binURL = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
    return binURL.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("models").path
}()

func nowMs() -> Double { CFAbsoluteTimeGetCurrent() * 1000.0 }

// MARK: - Safety Policy

let DEFAULT_DENY_APPS: Set<String> = [
    "keychain access", "com.apple.keychainaccess",
    "passwords", "com.apple.passwords",
    "1password", "com.1password.1password",
    "bitwarden", "com.bitwarden.desktop",
    "lastpass", "keepassxc", "org.keepassxc.keepassxc",
    "wallet", "apple pay",
]

let EXTRA_DENY_APPS: Set<String> = Set(
    (ProcessInfo.processInfo.environment["MAC_CUA_DENY_APPS"] ?? "")
        .split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces).lowercased() }.filter { !$0.isEmpty }
)
let DENY_APPS = DEFAULT_DENY_APPS.union(EXTRA_DENY_APPS)

let ALLOW_APPS: Set<String> = Set(
    (ProcessInfo.processInfo.environment["MAC_CUA_ALLOWED_APPS"] ?? "")
        .split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces).lowercased() }.filter { !$0.isEmpty }
)

func checkAppPolicy(name: String, bundleId: String) throws {
    let cands = [name.trimmingCharacters(in: .whitespaces).lowercased(),
                 bundleId.trimmingCharacters(in: .whitespaces).lowercased()].filter { !$0.isEmpty }
    for c in cands {
        if DENY_APPS.contains(c) || DENY_APPS.contains(where: { c.contains($0) }) {
            throw NSError(domain: "MacCUA", code: 403, userInfo: [
                NSLocalizedDescriptionKey: "Blocked by safety denylist: protected app '\(name.isEmpty ? bundleId : name)'"
            ])
        }
    }
    if !ALLOW_APPS.isEmpty && !cands.isEmpty {
        let ok = cands.contains { c in ALLOW_APPS.contains(c) || ALLOW_APPS.contains(where: { c.contains($0) }) }
        if !ok {
            throw NSError(domain: "MacCUA", code: 403, userInfo: [
                NSLocalizedDescriptionKey: "Blocked by MAC_CUA_ALLOWED_APPS: '\(name.isEmpty ? bundleId : name)'"
            ])
        }
    }
}

func checkFrontmostPolicy() throws -> (name: String, bundleId: String, pid: Int32) {
    guard let f = NSWorkspace.shared.frontmostApplication else { return ("", "", 0) }
    let name = f.localizedName ?? ""
    let bid = f.bundleIdentifier ?? ""
    try checkAppPolicy(name: name, bundleId: bid)
    return (name, bid, f.processIdentifier)
}

// MARK: - Math & Image Helpers

func l2Normalize(_ v: [Float]) -> [Float] {
    var normSq: Float = 0
    vDSP_svesq(v, 1, &normSq, vDSP_Length(v.count))
    let inv = normSq > 1e-12 ? (1.0 / sqrt(normSq)) : 1.0
    var out = [Float](repeating: 0, count: v.count)
    var s = inv
    vDSP_vsmul(v, 1, &s, &out, 1, vDSP_Length(v.count))
    return out
}

func dotProduct(_ a: [Float], _ b: [Float]) -> Float {
    var res: Float = 0
    vDSP_dotpr(a, 1, b, 1, &res, vDSP_Length(min(a.count, b.count)))
    return res
}

let METAL_CI_CONTEXT: CIContext? = {
    guard let dev = MTLCreateSystemDefaultDevice() else { return nil }
    return CIContext(mtlDevice: dev, options: [.cacheIntermediates: false])
}()

func resizePixelBufferMetal(_ pb: CVPixelBuffer, targetW: Int, targetH: Int) -> CGImage? {
    let srcW = CVPixelBufferGetWidth(pb)
    let srcH = CVPixelBufferGetHeight(pb)
    guard srcW > 0, srcH > 0, targetW > 0, targetH > 0 else { return nil }
    if let ciCtx = METAL_CI_CONTEXT {
        let sx = CGFloat(targetW) / CGFloat(srcW)
        let sy = CGFloat(targetH) / CGFloat(srcH)
        let ci = CIImage(cvPixelBuffer: pb).transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        if let cg = ciCtx.createCGImage(ci, from: CGRect(x: 0, y: 0, width: targetW, height: targetH)) {
            return cg
        }
    }
    // Accelerate vImage SIMD fallback if Metal unavailable
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
    var src = vImage_Buffer(
        data: base,
        height: vImagePixelCount(srcH),
        width: vImagePixelCount(srcW),
        rowBytes: CVPixelBufferGetBytesPerRow(pb)
    )
    let dstRowBytes = targetW * 4
    guard let dstData = NSMutableData(length: dstRowBytes * targetH) else { return nil }
    var dst = vImage_Buffer(data: dstData.mutableBytes, height: vImagePixelCount(targetH), width: vImagePixelCount(targetW), rowBytes: dstRowBytes)
    guard vImageScale_ARGB8888(&src, &dst, nil, vImage_Flags(kvImageNoFlags)) == kvImageNoError,
          let provider = CGDataProvider(data: dstData as CFData) else { return nil }
    let bmpInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
    return CGImage(
        width: targetW, height: targetH, bitsPerComponent: 8, bitsPerPixel: 32,
        bytesPerRow: dstRowBytes, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: bmpInfo, provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
    )
}

func resizeCGImage(_ img: CGImage, width: Int, height: Int) -> CGImage {
    if let ciCtx = METAL_CI_CONTEXT, img.width > 0, img.height > 0 {
        let sx = CGFloat(width) / CGFloat(img.width)
        let sy = CGFloat(height) / CGFloat(img.height)
        let ci = CIImage(cgImage: img).transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        if let cg = ciCtx.createCGImage(ci, from: CGRect(x: 0, y: 0, width: width, height: height)) {
            return cg
        }
    }
    let cs = CGColorSpaceCreateDeviceRGB()
    let ctx = CGContext(
        data: nil, width: width, height: height,
        bitsPerComponent: 8, bytesPerRow: width * 4,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    ctx.interpolationQuality = .medium
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: width, height: height))
    return ctx.makeImage()!
}

func fnv1aCropHash(_ img: CGImage) -> UInt64 {
    var bytes = [UInt8](repeating: 0, count: 16 * 16 * 4)
    bytes.withUnsafeMutableBytes { ptr in
        let ctx = CGContext(
            data: ptr.baseAddress, width: 16, height: 16,
            bitsPerComponent: 8, bytesPerRow: 16 * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: 16, height: 16))
    }
    var h: UInt64 = 14695981039346656037
    for b in bytes {
        h ^= UInt64(b >> 4)
        h &*= 1099511628211
    }
    return h
}

func savePNG(_ img: CGImage, to path: String) throws -> Int {
    let rep = NSBitmapImageRep(cgImage: img)
    guard let data = rep.representation(using: .png, properties: [:]) else {
        throw NSError(domain: "MacCUA", code: 500, userInfo: [NSLocalizedDescriptionKey: "Failed to encode PNG"])
    }
    let url = URL(fileURLWithPath: path)
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try data.write(to: url)
    return data.count
}

// MARK: - Zero-Copy SCStream Ring Buffer + Fallback One-Shot Grabber

struct CaptureResult {
    let image: CGImage
    let logicalBounds: CGRect
    let source: String // "scstream_ring" | "sck_oneshot"
}

final class LiveScreenStream: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var stream: SCStream?
    private var latestBuffer: CVPixelBuffer?
    private var logicalBounds: CGRect = CGRect(x: 0, y: 0, width: 1920, height: 1080)
    private var activeDisplayIdx: Int = 0
    private var activeDisplayId: CGDirectDisplayID = CGMainDisplayID()
    private var displayCount: Int = 1
    private var frameCount: Int = 0
    private var lastFrameTs: Double = 0
    private var lastError: String = ""
    private var retryAttempt: Int = 0
    private var startInFlight = false
    private var startAttemptTs: Double = 0
    private var watchdog: DispatchSourceTimer?
    private let videoQueue = DispatchQueue(label: "mac.cua.scstream", qos: .userInteractive)

    var isRunning: Bool {
        lock.lock(); defer { lock.unlock() }
        return stream != nil && latestBuffer != nil
    }

    var displayIndex: Int {
        lock.lock(); defer { lock.unlock() }
        return activeDisplayIdx
    }

    var stats: [String: Any] {
        lock.lock(); defer { lock.unlock() }
        var d: [String: Any] = [
            "active": stream != nil,
            "frames_received": frameCount,
            "has_buffer": latestBuffer != nil,
            "display_index": activeDisplayIdx,
            "display_id": Int(activeDisplayId),
            "display_count": displayCount,
        ]
        if !lastError.isEmpty { d["last_error"] = lastError }
        return d
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        lock.lock()
        let idx = activeDisplayIdx
        if self.stream === stream {
            self.stream = nil
            self.latestBuffer = nil
            self.lastError = error.localizedDescription
        }
        lock.unlock()
        // Auto-recover after sleep/wake or display reconfiguration
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            self?.start(displayIndex: idx)
        }
    }

    /// Repeating liveness check: SCStream start hangs silently on some systems
    /// (completion handler never fires, first frame never arrives). Without this
    /// the stream stays nil forever with no error and no retry.
    func startWatchdog() {
        guard watchdog == nil else { return }
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now() + 4, repeating: 4)
        timer.setEventHandler { [weak self] in
            guard let self = self else { return }
            self.lock.lock()
            let hasStream = self.stream != nil
            let frames = self.frameCount
            let inFlight = self.startInFlight
            let attemptAge = self.startAttemptTs > 0 ? nowMs() - self.startAttemptTs : .greatestFiniteMagnitude
            self.lock.unlock()
            if inFlight && attemptAge < 8000 { return }                    // give the in-flight start time
            if hasStream && frames > 0 { return }                        // healthy
            if hasStream && frames == 0 && attemptAge < 8000 { return }  // fresh stream, first frame pending
            self.start(displayIndex: self.activeDisplayIdx)              // dead or hung -> (re)start
        }
        timer.resume()
        watchdog = timer
    }

    func start(displayIndex reqIdx: Int = 0) {
        lock.lock()
        startInFlight = true
        startAttemptTs = nowMs()
        lock.unlock()
        SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: true) { [weak self] content, err in
            guard let self = self else { return }
            if let err = err {
                self.lock.lock()
                self.lastError = err.localizedDescription
                self.startInFlight = false
                let tries = self.retryAttempt
                self.retryAttempt += 1
                self.lock.unlock()
                if tries < 4 {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
                        self?.start(displayIndex: reqIdx)
                    }
                }
                return
            }
            guard let displays = content?.displays, !displays.isEmpty else {
                self.lock.lock(); self.startInFlight = false; self.lock.unlock()
                return
            }
            let idx = min(displays.count - 1, max(0, reqIdx))
            let disp = displays[idx]
            let filter = SCContentFilter(display: disp, excludingWindows: [])
            let cfg = SCStreamConfiguration()
            let matchingScreen = NSScreen.screens.first(where: {
                ($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? CGDirectDisplayID) == disp.displayID
            }) ?? NSScreen.screens.first
            let scale = matchingScreen?.backingScaleFactor ?? 2.0
            cfg.width = Int(CGFloat(disp.width) * scale)
            cfg.height = Int(CGFloat(disp.height) * scale)
            cfg.pixelFormat = kCVPixelFormatType_32BGRA
            cfg.minimumFrameInterval = CMTime(value: 1, timescale: 30)
            cfg.queueDepth = 6
            cfg.showsCursor = false
            cfg.scalesToFit = true

            let cgBounds = CGDisplayBounds(disp.displayID)
            let bounds = cgBounds.width > 0 ? cgBounds : CGRect(x: 0, y: 0, width: disp.width, height: disp.height)

            self.lock.lock()
            let oldStream = self.stream
            self.stream = nil
            self.latestBuffer = nil
            self.logicalBounds = bounds
            self.activeDisplayIdx = idx
            self.activeDisplayId = disp.displayID
            self.displayCount = displays.count
            self.lock.unlock()

            oldStream?.stopCapture { _ in }

            let s = SCStream(filter: filter, configuration: cfg, delegate: self)
            do {
                try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: self.videoQueue)
                s.startCapture { [weak self] startErr in
                    guard let self = self else { return }
                    if let startErr = startErr {
                        self.lock.lock()
                        self.lastError = startErr.localizedDescription
                        self.startInFlight = false
                        let tries = self.retryAttempt
                        self.retryAttempt += 1
                        self.lock.unlock()
                        if tries < 4 {
                            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
                                self?.start(displayIndex: idx)
                            }
                        }
                    } else {
                        self.lock.lock()
                        self.stream = s
                        self.startInFlight = false
                        self.lastError = ""
                        self.retryAttempt = 0
                        self.lock.unlock()
                    }
                }
            } catch {
                self.lock.lock()
                self.lastError = error.localizedDescription
                self.startInFlight = false
                self.lock.unlock()
            }
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, sampleBuffer.isValid,
              let pb = CMSampleBufferGetImageBuffer(sampleBuffer)
        else { return }
        lock.lock()
        latestBuffer = pb
        frameCount += 1
        lastFrameTs = nowMs()
        lock.unlock()
    }

    func grabRawBuffer() -> (CVPixelBuffer, CGRect)? {
        lock.lock()
        defer { lock.unlock() }
        guard let pb = latestBuffer else { return nil }
        return (pb, logicalBounds)
    }

    func grabLatest(maxPixelWidth: Int? = nil) -> CaptureResult? {
        lock.lock()
        guard let pb = latestBuffer else { lock.unlock(); return nil }
        let bounds = logicalBounds
        // Stale-frame guard: SCStream only pushes frames on real display updates, so a
        // quiet or partially-broken display can leave a seconds-old buffer in the ring
        // while the screen has actually changed. Refuse frames older than 600ms — every
        // caller falls back to an authoritative one-shot capture.
        let stale = lastFrameTs > 0 && (nowMs() - lastFrameTs) > 600
        lock.unlock()
        if stale { return nil }

        let srcW = CVPixelBufferGetWidth(pb)
        let srcH = CVPixelBufferGetHeight(pb)
        if let maxW = maxPixelWidth, srcW > maxW {
            let targetH = max(1, Int(round(Double(srcH) * Double(maxW) / Double(srcW))))
            if let scaled = resizePixelBufferMetal(pb, targetW: maxW, targetH: targetH) {
                return CaptureResult(image: scaled, logicalBounds: bounds, source: "scstream_metal")
            }
        }

        var cgOut: CGImage?
        let status = VTCreateCGImageFromCVPixelBuffer(pb, options: nil, imageOut: &cgOut)
        guard status == noErr, let cg = cgOut else { return nil }
        return CaptureResult(image: cg, logicalBounds: bounds, source: "scstream_ring")
    }
}

// MARK: - Background AXObserver Push-Invalidation Cache

final class LiveAXTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var observer: AXObserver?
    private var observedPid: Int32 = 0
    private var dirty: Bool = true
    private var cachedPid: Int32 = 0
    private var cachedBounds: CGRect = .zero
    private var cachedAtMs: Double = 0
    private var cachedEntities: [UIEntity] = []
    private var pushEvents: Int = 0
    private var cacheHits: Int = 0
    private var cacheMisses: Int = 0

    var pushEventCount: Int {
        lock.lock(); defer { lock.unlock() }
        return pushEvents
    }

    var stats: [String: Any] {
        lock.lock(); defer { lock.unlock() }
        return [
            "observed_pid": Int(observedPid),
            "push_events": pushEvents,
            "cache_hits": cacheHits,
            "cache_misses": cacheMisses,
            "dirty": dirty,
        ]
    }

    func start() {
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification,
            object: nil,
            queue: .main
        ) { [weak self] note in
            if let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication {
                self?.attach(pid: app.processIdentifier)
            } else {
                self?.markDirty()
            }
        }
        if let front = NSWorkspace.shared.frontmostApplication {
            attach(pid: front.processIdentifier)
        }
    }

    func markDirty() {
        lock.lock()
        dirty = true
        lock.unlock()
    }

    fileprivate func onAXPush() {
        lock.lock()
        dirty = true
        pushEvents += 1
        lock.unlock()
    }

    func attach(pid: Int32) {
        guard AXIsProcessTrusted(), pid > 0 else { return }
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.lock.lock()
            if self.observedPid == pid && self.observer != nil {
                self.dirty = true
                self.lock.unlock()
                return
            }
            if let old = self.observer {
                CFRunLoopRemoveSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(old), .defaultMode)
                self.observer = nil
            }
            self.observedPid = pid
            self.dirty = true
            self.lock.unlock()

            var obs: AXObserver?
            let cb: AXObserverCallback = { _, _, _, refcon in
                guard let refcon = refcon else { return }
                let tracker = Unmanaged<LiveAXTracker>.fromOpaque(refcon).takeUnretainedValue()
                tracker.onAXPush()
            }
            guard AXObserverCreate(pid, cb, &obs) == .success, let newObs = obs else { return }
            let appEl = axAppElement(pid)
            let refcon = Unmanaged.passUnretained(self).toOpaque()
            let notifs = [
                kAXFocusedUIElementChangedNotification,
                kAXWindowCreatedNotification,
                kAXUIElementDestroyedNotification,
                kAXValueChangedNotification,
                kAXTitleChangedNotification,
                kAXSelectedChildrenChangedNotification,
                kAXLayoutChangedNotification,
            ]
            for n in notifs {
                AXObserverAddNotification(newObs, appEl, n as CFString, refcon)
            }
            CFRunLoopAddSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(newObs), .defaultMode)
            self.lock.lock()
            self.observer = newObs
            self.lock.unlock()
        }
    }

    func getCached(pid: Int32, bounds: CGRect, maxAgeMs: Double = 2000.0) -> [UIEntity]? {
        lock.lock(); defer { lock.unlock() }
        if !dirty && pid == cachedPid && pid == observedPid && bounds == cachedBounds && (nowMs() - cachedAtMs) < maxAgeMs {
            cacheHits += 1
            return cachedEntities
        }
        cacheMisses += 1
        return nil
    }

    func store(pid: Int32, bounds: CGRect, entities: [UIEntity]) {
        lock.lock()
        cachedPid = pid
        cachedBounds = bounds
        cachedEntities = entities
        cachedAtMs = nowMs()
        dirty = false
        lock.unlock()
        if pid != observedPid { attach(pid: pid) }
    }
}

// MARK: - OS-Level Hardware Kill Switch + Passive Shadow Demonstration Recorder (CGEventTap)

let DEFAULT_DATASETS_DIR = ProcessInfo.processInfo.environment["MAC_CUA_DATASETS_DIR"]
    ?? "\(NSHomeDirectory())/.mac-cua/datasets"

struct RawRecordedEvent {
    let type: String // "click" | "right_click" | "double_click" | "scroll" | "key"
    let tsMs: Double
    let x: Double
    let y: Double
    let keyCode: Int
    let keyName: String
    let char: String
    let modifiers: [String]
    let scrollDx: Int
    let scrollDy: Int
}

func modifierNames(_ flags: CGEventFlags) -> [String] {
    var out: [String] = []
    if flags.contains(.maskCommand) { out.append("cmd") }
    if flags.contains(.maskControl) { out.append("ctrl") }
    if flags.contains(.maskAlternate) { out.append("opt") }
    if flags.contains(.maskShift) { out.append("shift") }
    return out
}

func reverseKeyName(_ code: Int64) -> String {
    switch code {
    case 36: return "return"
    case 48: return "tab"
    case 49: return "space"
    case 51: return "backspace"
    case 53: return "escape"
    case 117: return "forwarddelete"
    case 123: return "left"
    case 124: return "right"
    case 125: return "down"
    case 126: return "up"
    default:
        for (k, v) in KEY_MAP where Int64(v) == code { return k }
        return "key_\(code)"
    }
}

final class ShadowRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "mac.cua.recorder", qos: .utility)
    private var active: Bool = false
    private var recordSynthetic: Bool = false
    private var includeImages: Bool = false
    private var episodeId: String = ""
    private var taskName: String = ""
    private var episodeDir: String = ""
    private var stepsPath: String = ""
    private var startedAtISO: String = ""
    private var startedAtMs: Double = 0
    private var stepCount: Int = 0
    private var skippedSensitive: Int = 0
    private var droppedNoFrame: Int = 0
    private var lastScrollTs: Double = 0
    private var gridCols: Int = DEFAULT_GRID_COLS
    private var gridRows: Int = DEFAULT_GRID_ROWS
    private var microSub: Int = DEFAULT_MICRO_SUB
    private var recentEvents: [[String: Any]] = []
    private var lastBounds: CGRect = CGRect(x: 0, y: 0, width: 1920, height: 1080)

    var isRecording: Bool {
        lock.lock(); defer { lock.unlock() }
        return active
    }

    var shouldRecordSynthetic: Bool {
        lock.lock(); defer { lock.unlock() }
        return recordSynthetic
    }

    var status: [String: Any] {
        lock.lock(); defer { lock.unlock() }
        return [
            "recording": active,
            "episode_id": episodeId,
            "task": taskName,
            "path": episodeDir,
            "steps_recorded": stepCount,
            "skipped_sensitive": skippedSensitive,
            "dropped": droppedNoFrame,
            "include_images": includeImages,
            "record_synthetic": recordSynthetic,
            "duration_s": active ? round(((nowMs() - startedAtMs) / 1000.0) * 10) / 10 : 0,
            "recent_events": recentEvents,
        ]
    }

    func start(
        task: String,
        outputDir: String?,
        includeImages: Bool,
        recordSynthetic: Bool,
        gridCols: Int,
        gridRows: Int,
        microSub: Int,
        bounds: CGRect
    ) throws -> [String: Any] {
        let base = (outputDir?.isEmpty == false) ? outputDir! : DEFAULT_DATASETS_DIR
        let cleanSlug = task.lowercased().map { c -> Character in
            (c.isLetter || c.isNumber || c == "-" || c == "_") ? c : "_"
        }
        let slug = String(cleanSlug).trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        let df = DateFormatter()
        df.dateFormat = "yyyyMMdd_HHmmss"
        let epId = "\(df.string(from: Date()))_\(slug.isEmpty ? "demo" : String(slug.prefix(32)))"
        let dir = "\(base)/\(epId)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let sp = "\(dir)/steps.jsonl"
        FileManager.default.createFile(atPath: sp, contents: Data())
        let iso = ISO8601DateFormatter().string(from: Date())

        lock.lock()
        self.active = true
        self.recordSynthetic = recordSynthetic
        self.includeImages = includeImages
        self.episodeId = epId
        self.taskName = task.isEmpty ? "demo" : task
        self.episodeDir = dir
        self.stepsPath = sp
        self.startedAtISO = iso
        self.startedAtMs = nowMs()
        self.stepCount = 0
        self.skippedSensitive = 0
        self.droppedNoFrame = 0
        self.lastScrollTs = 0
        self.gridCols = gridCols
        self.gridRows = gridRows
        self.microSub = microSub
        self.recentEvents = []
        self.lastBounds = bounds
        lock.unlock()

        return status
    }

    func enqueue(event: RawRecordedEvent, engine: ANEFuseEngine) {
        lock.lock()
        guard active else { lock.unlock(); return }
        if event.type == "scroll" && (event.tsMs - lastScrollTs) < 250 {
            lock.unlock(); return
        }
        if event.type == "scroll" { lastScrollTs = event.tsMs }
        let sp = stepsPath
        let dir = episodeDir
        let incImg = includeImages
        let t0 = startedAtMs
        let gc = gridCols
        let gr = gridRows
        let gm = microSub
        lock.unlock()

        guard let (pb, bounds) = engine.screenStream.grabRawBuffer() else {
            lock.lock(); droppedNoFrame += 1; lock.unlock()
            return
        }

        queue.async { [weak self, weak engine] in
            autoreleasepool {
            guard let self = self, let engine = engine else { return }
            // Never record sensitive apps (Passwords, Keychain, 1Password, etc.)
            do {
                _ = try checkFrontmostPolicy()
            } catch {
                self.lock.lock(); self.skippedSensitive += 1; self.lock.unlock()
                return
            }

            self.lock.lock()
            let curStep = self.stepCount
            self.stepCount += 1
            self.lastBounds = bounds
            self.lock.unlock()

            let imgPath: String? = incImg ? "\(dir)/step_\(String(format: "%04d", curStep)).png" : nil
            guard let stepObj = engine.buildRecordedStep(
                stepIndex: curStep,
                relTsMs: max(0, event.tsMs - t0),
                pixelBuffer: pb,
                bounds: bounds,
                event: event,
                gridCols: gc,
                gridRows: gr,
                microSub: gm,
                saveImagePath: imgPath
            ) else {
                self.lock.lock(); self.droppedNoFrame += 1; self.lock.unlock()
                return
            }

            if let data = try? JSONSerialization.data(withJSONObject: stepObj),
               let fh = FileHandle(forWritingAtPath: sp) {
                fh.seekToEndOfFile()
                fh.write(data + Data([0x0A]))
                try? fh.close()
            }

            let act = (stepObj["action"] as? [String: Any]) ?? [:]
            let summary: [String: Any] = [
                "step": curStep,
                "type": act["type"] ?? event.type,
                "cell": act["cell"] ?? "",
                "micro_cell": act["micro_cell"] ?? "",
                "cell_dx": act["cell_dx"] ?? 0.5,
                "cell_dy": act["cell_dy"] ?? 0.5,
                "target": act["target_label"] ?? "",
                "key": act["key_name"] ?? "",
                "app": stepObj["app"] ?? "",
            ]
            self.lock.lock()
            self.recentEvents.append(summary)
            if self.recentEvents.count > 15 { self.recentEvents.removeFirst() }
            self.lock.unlock()
            }
        }
    }

    func stop() -> [String: Any] {
        lock.lock()
        let wasActive = active
        active = false
        lock.unlock()

        // Wait for all queued background observation encodings to flush cleanly
        queue.sync {}

        lock.lock()
        let epId = episodeId
        let task = taskName
        let dir = episodeDir
        let steps = stepCount
        let dur = wasActive ? round(((nowMs() - startedAtMs) / 1000.0) * 10) / 10 : 0
        let gc = gridCols
        let gr = gridRows
        let gm = microSub
        let b = lastBounds
        let started = startedAtISO
        let skipped = skippedSensitive
        let dropped = droppedNoFrame
        lock.unlock()

        if !dir.isEmpty {
            let meta: [String: Any] = [
                "episode_id": epId,
                "task": task,
                "started_at": started,
                "ended_at": ISO8601DateFormatter().string(from: Date()),
                "duration_s": dur,
                "steps": steps,
                "skipped_sensitive": skipped,
                "dropped": dropped,
                "grid_cols": gc,
                "grid_rows": gr,
                "micro_sub": gm,
                "bounds": ["x": Int(b.origin.x), "y": Int(b.origin.y), "w": Int(b.width), "h": Int(b.height)],
            ]
            if let data = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted]) {
                try? data.write(to: URL(fileURLWithPath: "\(dir)/meta.json"))
            }
        }
        return [
            "recording": false,
            "episode_id": epId,
            "task": task,
            "path": dir,
            "steps": steps,
            "duration_s": dur,
            "skipped_sensitive": skipped,
            "dropped": dropped,
        ]
    }

    func listEpisodes(baseDir: String? = nil) -> [[String: Any]] {
        let base = (baseDir?.isEmpty == false) ? baseDir! : DEFAULT_DATASETS_DIR
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: base) else { return [] }
        var out: [[String: Any]] = []
        for name in items.sorted(by: >) {
            let metaPath = "\(base)/\(name)/meta.json"
            if let data = try? Data(contentsOf: URL(fileURLWithPath: metaPath)),
               var obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                obj["path"] = "\(base)/\(name)"
                out.append(obj)
            }
        }
        return out
    }
}

final class KillSwitchMonitor: @unchecked Sendable {
    private let lock = NSLock()
    private var tripped: Bool = false
    private var reason: String = ""
    private var tapActive: Bool = false
    private var batchRunning: Bool = false
    private var lastSyntheticPt: CGPoint? = nil
    private var lastSyntheticTs: Double = 0
    private var lastSyntheticActionTs: Double = 0
    private var eventTap: CFMachPort?
    weak var engineRef: ANEFuseEngine?

    var status: [String: Any] {
        lock.lock(); defer { lock.unlock() }
        return [
            "tripped": tripped,
            "reason": reason,
            "tap_active": tapActive,
            "hotkey": "Ctrl+Opt+Cmd+Esc",
        ]
    }

    func isTripped() -> (Bool, String) {
        lock.lock(); defer { lock.unlock() }
        return (tripped, reason)
    }

    func checkAllowed() throws {
        let (t, r) = isTripped()
        if t {
            throw NSError(domain: "MacCUA", code: 423, userInfo: [
                NSLocalizedDescriptionKey: "Hardware kill switch active (\(r)). Call reset_kill_switch or click Resume in Studio."
            ])
        }
    }

    func trip(reason r: String) {
        lock.lock()
        tripped = true
        reason = r
        lock.unlock()
    }

    func reset() {
        lock.lock()
        tripped = false
        reason = ""
        lock.unlock()
    }

    func setBatchRunning(_ running: Bool) {
        lock.lock()
        batchRunning = running
        if !running { lastSyntheticPt = nil }
        lock.unlock()
    }

    func noteSyntheticPoint(_ pt: CGPoint) {
        lock.lock()
        lastSyntheticPt = pt
        lastSyntheticTs = nowMs()
        lastSyntheticActionTs = lastSyntheticTs
        lock.unlock()
    }

    func noteSyntheticAction() {
        lock.lock()
        lastSyntheticActionTs = nowMs()
        lock.unlock()
    }

    fileprivate func handleEvent(type: CGEventType, event: CGEvent) {
        let now = nowMs()
        if type == .keyDown {
            let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
            let flags = event.flags
            // Ctrl + Opt + Cmd + Escape (keycode 53)
            if keyCode == 53 && flags.contains(.maskCommand) && flags.contains(.maskControl) && flags.contains(.maskAlternate) {
                trip(reason: "hotkey Ctrl+Opt+Cmd+Esc")
                return
            }
        } else if type == .mouseMoved || type == .leftMouseDragged || type == .rightMouseDragged {
            lock.lock()
            // Override detection once required an active batch — a human
            // grabbing the mouse between two batch-of-one ops (the pilot's
            // recorded-batch path) or during a long move/drag fell through.
            // Any recent synthetic actuation now counts, and every synthetic
            // step updates lastSyntheticPt so our own events can't self-trip.
            let active = batchRunning || (now - lastSyntheticActionTs) < 2000
            let target = lastSyntheticPt
            let ts = lastSyntheticTs
            lock.unlock()
            if active, let tgt = target, (now - ts) > 35 {
                let loc = event.location
                let dist = hypot(loc.x - tgt.x, loc.y - tgt.y)
                if dist > 280 {
                    trip(reason: "human mouse override (moved \(Int(dist))px during actuation)")
                }
            }
            return
        }

        // Passive Shadow Demonstration Recorder hook (<0.05ms on main runloop)
        guard let eng = engineRef, eng.recorder.isRecording else { return }
        lock.lock()
        let synthTs = lastSyntheticActionTs
        lock.unlock()
        if !eng.recorder.shouldRecordSynthetic && (now - synthTs) < 120 { return }

        let loc = event.location
        let mods = modifierNames(event.flags)
        var rawEv: RawRecordedEvent? = nil
        switch type {
        case .leftMouseDown:
            let clicks = event.getIntegerValueField(.mouseEventClickState)
            rawEv = RawRecordedEvent(
                type: clicks >= 2 ? "double_click" : "click",
                tsMs: now, x: Double(loc.x), y: Double(loc.y),
                keyCode: 0, keyName: "", char: "", modifiers: mods, scrollDx: 0, scrollDy: 0
            )
        case .rightMouseDown:
            rawEv = RawRecordedEvent(
                type: "right_click",
                tsMs: now, x: Double(loc.x), y: Double(loc.y),
                keyCode: 0, keyName: "", char: "", modifiers: mods, scrollDx: 0, scrollDy: 0
            )
        case .scrollWheel:
            let dy = Int(event.getIntegerValueField(.scrollWheelEventDeltaAxis1))
            let dx = Int(event.getIntegerValueField(.scrollWheelEventDeltaAxis2))
            if dx != 0 || dy != 0 {
                rawEv = RawRecordedEvent(
                    type: "scroll",
                    tsMs: now, x: Double(loc.x), y: Double(loc.y),
                    keyCode: 0, keyName: "", char: "", modifiers: mods, scrollDx: dx, scrollDy: dy
                )
            }
        case .keyDown:
            let kc = event.getIntegerValueField(.keyboardEventKeycode)
            var len = 0
            var ubuf = [UniChar](repeating: 0, count: 4)
            event.keyboardGetUnicodeString(maxStringLength: 4, actualStringLength: &len, unicodeString: &ubuf)
            let ch = len > 0 ? String(utf16CodeUnits: ubuf, count: len) : ""
            rawEv = RawRecordedEvent(
                type: "key",
                tsMs: now, x: Double(loc.x), y: Double(loc.y),
                keyCode: Int(kc), keyName: reverseKeyName(kc), char: ch, modifiers: mods, scrollDx: 0, scrollDy: 0
            )
        default:
            break
        }
        if let ev = rawEv {
            eng.recorder.enqueue(event: ev, engine: eng)
        }
    }

    func start(engine: ANEFuseEngine) {
        self.engineRef = engine
        let mask: CGEventMask =
            (1 << CGEventType.keyDown.rawValue) |
            (1 << CGEventType.mouseMoved.rawValue) |
            (1 << CGEventType.leftMouseDown.rawValue) |
            (1 << CGEventType.rightMouseDown.rawValue) |
            (1 << CGEventType.scrollWheel.rawValue) |
            (1 << CGEventType.leftMouseDragged.rawValue) |
            (1 << CGEventType.rightMouseDragged.rawValue) |
            (1 << CGEventType.leftMouseUp.rawValue) |
            (1 << CGEventType.rightMouseUp.rawValue) |
            (1 << CGEventType.otherMouseDown.rawValue) |
            (1 << CGEventType.otherMouseUp.rawValue)
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        let cb: CGEventTapCallBack = { _, type, event, refcon in
            if let refcon = refcon {
                let mon = Unmanaged<KillSwitchMonitor>.fromOpaque(refcon).takeUnretainedValue()
                mon.handleEvent(type: type, event: event)
            }
            return Unmanaged.passUnretained(event)
        }
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: cb,
            userInfo: refcon
        ) else {
            return
        }
        let src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), src, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        lock.lock()
        eventTap = tap
        tapActive = true
        lock.unlock()
    }
}

func captureScreenSCK(appQuery: String? = nil, windowId: Int? = nil, displayIndex: Int = 0, maxPixelWidth: Int? = nil) throws -> CaptureResult {
    let sem = DispatchSemaphore(value: 0)
    var outResult: CaptureResult?
    var outError: Error?

    SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: true) { content, err in
        if let err = err {
            outError = err; sem.signal(); return
        }
        guard let content = content else {
            outError = NSError(domain: "MacCUA", code: 500, userInfo: [NSLocalizedDescriptionKey: "SCShareableContent returned nil"])
            sem.signal(); return
        }
        let filter: SCContentFilter
        let logicalRect: CGRect
        var displayScale: CGFloat = NSScreen.screens.first?.backingScaleFactor ?? 2.0

        if let wid = windowId, let win = content.windows.first(where: { Int($0.windowID) == wid }) {
            filter = SCContentFilter(desktopIndependentWindow: win)
            logicalRect = win.frame
        } else if let aq = appQuery, !aq.isEmpty {
            let lower = aq.lowercased()
            guard let win = content.windows.first(where: {
                $0.isOnScreen && $0.frame.width > 40 && $0.frame.height > 40 &&
                (($0.owningApplication?.applicationName.lowercased().contains(lower) == true) ||
                 ($0.owningApplication?.bundleIdentifier.lowercased().contains(lower) == true))
            }) else {
                outError = NSError(domain: "MacCUA", code: 404, userInfo: [NSLocalizedDescriptionKey: "No visible window for app '\(aq)'"])
                sem.signal(); return
            }
            filter = SCContentFilter(desktopIndependentWindow: win)
            logicalRect = win.frame
        } else {
            guard !content.displays.isEmpty else {
                outError = NSError(domain: "MacCUA", code: 500, userInfo: [NSLocalizedDescriptionKey: "No active display"])
                sem.signal(); return
            }
            let idx = min(content.displays.count - 1, max(0, displayIndex))
            let disp = content.displays[idx]
            filter = SCContentFilter(display: disp, excludingWindows: [])
            let cgB = CGDisplayBounds(disp.displayID)
            logicalRect = cgB.width > 0 ? cgB : CGRect(x: 0, y: 0, width: disp.width, height: disp.height)
            if let scr = NSScreen.screens.first(where: {
                ($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? CGDirectDisplayID) == disp.displayID
            }) {
                displayScale = scr.backingScaleFactor
            }
        }

        let cfg = SCStreamConfiguration()
        var targetW = Int(logicalRect.width * displayScale)
        var targetH = Int(logicalRect.height * displayScale)
        if let maxW = maxPixelWidth, targetW > maxW {
            let ratio = Double(maxW) / Double(targetW)
            targetW = maxW
            targetH = max(1, Int(Double(targetH) * ratio))
        }
        cfg.width = max(1, targetW)
        cfg.height = max(1, targetH)
        cfg.showsCursor = false
        cfg.scalesToFit = true

        SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg) { cg, capErr in
            if let capErr = capErr {
                outError = capErr
            } else if let cg = cg {
                outResult = CaptureResult(image: cg, logicalBounds: logicalRect, source: "sck_oneshot")
            } else {
                outError = NSError(domain: "MacCUA", code: 500, userInfo: [NSLocalizedDescriptionKey: "SCScreenshotManager returned nil"])
            }
            sem.signal()
        }
    }

    if sem.wait(timeout: .now() + 8.0) == .timedOut {
        throw NSError(domain: "MacCUA", code: 504, userInfo: [NSLocalizedDescriptionKey: "ScreenCaptureKit timed out after 8s"])
    }
    if let err = outError { throw err }
    guard let res = outResult else {
        throw NSError(domain: "MacCUA", code: 500, userInfo: [NSLocalizedDescriptionKey: "ScreenCaptureKit returned nil"])
    }
    return res
}

// MARK: - Accessibility (AXUIElement)

// A hung/beachballing app blocks AX attribute fetches for the system default
// (~6s) each — and every fetch runs under the daemon's global lock, so one
// stuck app freezes ALL clients. Cap per-message wait so a wedged app degrades
// to missing elements instead of a dead daemon.
func axAppElement(_ pid: Int32) -> AXUIElement {
    let el = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(el, 0.5)
    return el
}

func axCopyAttr(_ el: AXUIElement, _ attr: String) -> AnyObject? {
    var value: CFTypeRef?
    let err = AXUIElementCopyAttributeValue(el, attr as CFString, &value)
    guard err == .success, let v = value else { return nil }
    return v
}

func axString(_ el: AXUIElement, _ attr: String) -> String {
    guard let v = axCopyAttr(el, attr) else { return "" }
    if let s = v as? String { return s }
    if let n = v as? NSNumber { return n.stringValue }
    return ""
}

func axBool(_ el: AXUIElement, _ attr: String) -> Bool? {
    guard let v = axCopyAttr(el, attr) else { return nil }
    if let b = v as? Bool { return b }
    if let n = v as? NSNumber { return n.boolValue }
    return nil
}

func axActions(_ el: AXUIElement) -> [String] {
    var names: CFArray?
    guard AXUIElementCopyActionNames(el, &names) == .success, let arr = names as? [String] else { return [] }
    return arr
}

func axChildren(_ el: AXUIElement) -> [AXUIElement] {
    guard let v = axCopyAttr(el, kAXChildrenAttribute), let arr = v as? [AXUIElement] else { return [] }
    return arr
}

func axFrame(_ el: AXUIElement) -> CGRect? {
    guard let pv = axCopyAttr(el, kAXPositionAttribute),
          let sv = axCopyAttr(el, kAXSizeAttribute),
          CFGetTypeID(pv) == AXValueGetTypeID(),
          CFGetTypeID(sv) == AXValueGetTypeID()
    else { return nil }
    var pt = CGPoint.zero; var sz = CGSize.zero
    guard AXValueGetValue(pv as! AXValue, .cgPoint, &pt),
          AXValueGetValue(sv as! AXValue, .cgSize, &sz),
          sz.width > 2, sz.height > 2
    else { return nil }
    return CGRect(origin: pt, size: sz)
}

func findApp(query: String?, pidArg: Int32? = nil) -> NSRunningApplication? {
    if let p = pidArg { return NSRunningApplication(processIdentifier: p) }
    if let q = query, !q.isEmpty {
        let lower = q.lowercased()
        let apps = NSWorkspace.shared.runningApplications
        if let exact = apps.first(where: { $0.localizedName?.lowercased() == lower || $0.bundleIdentifier?.lowercased() == lower }) {
            return exact
        }
        if let partial = apps.first(where: { $0.localizedName?.lowercased().contains(lower) == true || $0.bundleIdentifier?.lowercased().contains(lower) == true }) {
            return partial
        }
        // Fallback: resolve newly-launched app PID directly from WindowServer (always live)
        if let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] {
            for w in list {
                let owner = ((w[kCGWindowOwnerName as String] as? String) ?? "").lowercased()
                if owner == lower || owner.contains(lower), let pid = w[kCGWindowOwnerPID as String] as? Int32 {
                    return NSRunningApplication(processIdentifier: pid)
                }
            }
        }
        return nil
    }
    return NSWorkspace.shared.frontmostApplication
}

func walkAXPath(pid: Int32, pathStr: String) -> AXUIElement? {
    var current = axAppElement(pid)
    let trimmed = pathStr.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return current }
    for part in trimmed.split(separator: ".") {
        guard let idx = Int(part) else { return nil }
        let kids = axChildren(current)
        guard idx >= 0 && idx < kids.count else { return nil }
        current = kids[idx]
    }
    return current
}

// MARK: - Unified Scene Graph Entity

struct UIEntity {
    var ref: String
    var source: String // "ax" | "ocr" | "icon" | "fused"
    var role: String
    var label: String
    var value: String
    var conf: Float
    var normRect: CGRect // [0..1] in captured bounds
    var screenRect: CGRect // logical macOS screen points
    var cell: String = ""
    var cellDx: Float = 0.5
    var cellDy: Float = 0.5
    var pid: Int32?
    var axPath: String?
    var actions: [String]
    var embedding: [Float]?

    func toDict(includeEmbedding: Bool) -> [String: Any] {
        var d: [String: Any] = [
            "ref": ref,
            "source": source,
            "role": role,
            "label": label,
            "cell": cell,
            "cell_offset": [round(Double(cellDx) * 1000.0) / 1000.0, round(Double(cellDy) * 1000.0) / 1000.0],
            "conf": round(Double(conf) * 1000.0) / 1000.0,
            "box": [
                "x": Int(round(screenRect.origin.x)),
                "y": Int(round(screenRect.origin.y)),
                "w": Int(round(screenRect.width)),
                "h": Int(round(screenRect.height)),
                "cx": Int(round(screenRect.midX)),
                "cy": Int(round(screenRect.midY)),
            ],
        ]
        if !value.isEmpty && value != label { d["value"] = value }
        if let p = pid { d["pid"] = Int(p) }
        if let ap = axPath { d["ax_path"] = ap }
        if !actions.isEmpty { d["actions"] = actions }
        if includeEmbedding, let emb = embedding { d["embedding"] = emb }
        return d
    }
}

// MARK: - Configurable Symbolic Coordinate Grid (default 24x14 A1..X14 + 5x5 micro-cells .1..25)

let DEFAULT_GRID_COLS = 24
let DEFAULT_GRID_ROWS = 14
let DEFAULT_MICRO_SUB = 5

func gridColToLetters(_ index: Int) -> String {
    var n = max(0, index)
    var s = ""
    repeat {
        let rem = n % 26
        s = String(UnicodeScalar(65 + rem)!) + s
        n = (n / 26) - 1
    } while n >= 0
    return s
}

func lettersToGridCol(_ str: String) -> Int? {
    guard !str.isEmpty else { return nil }
    var val = 0
    for scalar in str.unicodeScalars {
        guard scalar.value >= 65 && scalar.value <= 90 else { return nil }
        val = val * 26 + Int(scalar.value - 65) + 1
    }
    return val - 1
}

func clampGridDims(cols: Int, rows: Int, microSub: Int) -> (Int, Int, Int) {
    (min(64, max(4, cols)), min(48, max(4, rows)), min(8, max(2, microSub)))
}

func gridCellLocation(normX: CGFloat, normY: CGFloat, cols: Int = DEFAULT_GRID_COLS, rows: Int = DEFAULT_GRID_ROWS) -> (cell: String, dx: Float, dy: Float) {
    let fx = min(0.999999, max(0.0, normX)) * CGFloat(cols)
    let fy = min(0.999999, max(0.0, normY)) * CGFloat(rows)
    let cx = min(cols - 1, max(0, Int(floor(fx))))
    let cy = min(rows - 1, max(0, Int(floor(fy))))
    let dx = Float(min(1.0, max(0.0, fx - CGFloat(cx))))
    let dy = Float(min(1.0, max(0.0, fy - CGFloat(cy))))
    return ("\(gridColToLetters(cx))\(cy + 1)", dx, dy)
}

func gridCellName(normX: CGFloat, normY: CGFloat, cols: Int = DEFAULT_GRID_COLS, rows: Int = DEFAULT_GRID_ROWS) -> String {
    gridCellLocation(normX: normX, normY: normY, cols: cols, rows: rows).cell
}

func parseGridCellRect(
    _ cellStr: String,
    within bounds: CGRect,
    cols: Int = DEFAULT_GRID_COLS,
    rows: Int = DEFAULT_GRID_ROWS,
    microSub: Int = DEFAULT_MICRO_SUB
) -> CGRect? {
    let trimmed = cellStr.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
    let parts = trimmed.split(separator: ".", omittingEmptySubsequences: false)
    guard parts.count == 1 || parts.count == 2 else { return nil }
    let main = String(parts[0])
    guard main.count >= 2 else { return nil }

    var letterEnd = main.startIndex
    while letterEnd < main.endIndex, let sc = main[letterEnd].unicodeScalars.first, sc.value >= 65 && sc.value <= 90 {
        letterEnd = main.index(after: letterEnd)
    }
    let colLetters = String(main[..<letterEnd])
    let rowDigits = String(main[letterEnd...])
    guard let colIdx = lettersToGridCol(colLetters), colIdx >= 0 && colIdx < cols else { return nil }
    guard let rowNum = Int(rowDigits), rowNum >= 1 && rowNum <= rows else { return nil }
    let rowIdx = rowNum - 1

    let cellW = bounds.width / CGFloat(cols)
    let cellH = bounds.height / CGFloat(rows)
    var rect = CGRect(
        x: bounds.origin.x + CGFloat(colIdx) * cellW,
        y: bounds.origin.y + CGFloat(rowIdx) * cellH,
        width: cellW,
        height: cellH
    )

    // Optional micro-subcell (.1 .. .(microSub*microSub), row-major)
    if parts.count == 2 {
        let maxSub = microSub * microSub
        guard let sub = Int(parts[1]), sub >= 1 && sub <= maxSub else { return nil }
        let sCol = (sub - 1) % microSub
        let sRow = (sub - 1) / microSub
        let subW = rect.width / CGFloat(microSub)
        let subH = rect.height / CGFloat(microSub)
        rect = CGRect(
            x: rect.origin.x + CGFloat(sCol) * subW,
            y: rect.origin.y + CGFloat(sRow) * subH,
            width: subW,
            height: subH
        )
    }
    return rect
}

func fnv1aTileHash(_ img: CGImage) -> UInt64 {
    let w = 32, h = 18
    var bytes = [UInt8](repeating: 0, count: w * h * 4)
    bytes.withUnsafeMutableBytes { ptr in
        let ctx = CGContext(
            data: ptr.baseAddress, width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
    }
    var hash: UInt64 = 14695981039346656037
    for b in bytes {
        hash ^= UInt64(b >> 3)
        hash &*= 1099511628211
    }
    return hash
}

func rectIoU(_ a: CGRect, _ b: CGRect) -> Float {
    let inter = a.intersection(b)
    if inter.isNull || inter.width <= 0 || inter.height <= 0 { return 0 }
    let iArea = inter.width * inter.height
    let uArea = a.width * a.height + b.width * b.height - iArea
    return uArea > 1e-6 ? Float(iArea / uArea) : 0
}

// MARK: - ANE-Fuse Perception Engine (Warm Resident Models)

struct PrototypeMeta: Decodable {
    let count: Int
    let dim: Int
    let logit_scale: Float
    let logit_bias: Float
    let visual_alpha: Float
    let labels: [String]
    let is_negative: [Bool]?
    let has_visual: [Bool]?
}

struct TileCacheEntry {
    let hash: UInt64
    let det: [(CGRect, Float)]
    let ocr: [(CGRect, String, Float)]
}

let DEFAULT_CUSTOM_ICONS_PATH = ProcessInfo.processInfo.environment["MAC_CUA_CUSTOM_ICONS_PATH"]
    ?? "\(NSHomeDirectory())/.mac-cua/custom_icons.json"

struct CustomIconProto: Codable {
    let id: String
    let label: String
    let embedding: [Float]
    let created_at: String
    let box_w: Int
    let box_h: Int
}

struct IconClassResult {
    let label: String
    let prob: Float
    let rejected: Bool
    let rejectReason: String
    let emb: [Float]
}

final class ANEFuseEngine: @unchecked Sendable {
    let modelsDir: String
    let det640: MLModel?
    var det1280: MLModel? = nil
    let sigImg: MLModel?
    let labels: [String]
    let isNegative: [Bool]
    let hasVisual: [Bool]
    let txtProtos: [[Float]]
    let visProtos: [[Float]]
    let logitScale: Float
    let logitBias: Float
    let visualAlpha: Float
    var customIcons: [CustomIconProto] = []

    let screenStream = LiveScreenStream()
    let axTracker = LiveAXTracker()
    let killSwitch = KillSwitchMonitor()
    let recorder = ShadowRecorder()

    var cropCache: [UInt64: IconClassResult] = [:]
    var tileCache: [Int: TileCacheEntry] = [:]
    var lastBounds: CGRect = NSScreen.screens.first?.frame ?? CGRect(x: 0, y: 0, width: 1920, height: 1080)
    // Grid bounds are read by resolvePoint (actuation lane) while a
    // concurrent observe (perception lane) may rewrite them — lock the
    // access or a cell click can land on a torn/stale grid.
    private let gridBoundsLock = NSLock()
    private var _gridBounds: CGRect = NSScreen.screens.first?.frame ?? CGRect(x: 0, y: 0, width: 1920, height: 1080)
    var lastGridOriginBounds: CGRect {
        get { gridBoundsLock.lock(); defer { gridBoundsLock.unlock() }; return _gridBounds }
        set { gridBoundsLock.lock(); _gridBounds = newValue; gridBoundsLock.unlock() }
    }
    var gridCols: Int = DEFAULT_GRID_COLS
    var gridRows: Int = DEFAULT_GRID_ROWS
    var microSub: Int = DEFAULT_MICRO_SUB
    var lastStateEmb: [Float]? = nil
    var refCache: [String: UIEntity] = [:]
    // Persistent element identity: a ref issued for an element keeps naming
    // THAT element across observes (AX elements key on pid+axPath, others on
    // source/role/label + quantized geometry). Refs are never reused, so a
    // concurrent observe can never silently remap u5 onto a different control.
    var refIdByKey: [String: Int] = [:]
    var refSeq: Int = 0
    // refIdByKey/refCache/refSeenFrame are touched from the socket queue
    // (observe/resolvePoint/teachIcon) AND the recorder queue
    // (buildRecordedStep) — all access goes through refLock.
    let refLock = NSLock()
    // Frame of the last refCache refresh that saw each ref, and the frame of
    // the last full-screen observe. A ref not re-seen by the latest full
    // observe resolves to 410 instead of clicking a ghost.
    var refSeenFrame: [String: Int] = [:]
    var refCacheFullFrame: Int = 0
    // AX coverage is per-app (runAX queries the frontmost/queried app only), so
    // AX staleness needs a per-pid watermark — otherwise switching focus would
    // falsely expire every background app's AX refs.
    var refCacheAxFrameByPid: [Int32: Int] = [:]

    // Cooperative cancellation: a `cancel` RPC bumps the epoch; long ops
    // capture it at start and abort mid-loop when it moves. Ops started
    // after the cancel are unaffected (unlike the kill switch, which stays
    // tripped until explicitly reset).
    private let cancelLock = NSLock()
    private var _cancelEpoch = 0
    func currentCancelEpoch() -> Int {
        cancelLock.lock(); defer { cancelLock.unlock() }
        return _cancelEpoch
    }
    func cancelAllOps() {
        cancelLock.lock(); _cancelEpoch += 1; cancelLock.unlock()
    }
    func cancelledSince(_ epoch: Int) -> Bool {
        cancelLock.lock(); defer { cancelLock.unlock() }
        return _cancelEpoch != epoch
    }

    /// Would this ref still resolve right now — known AND fresh under its
    /// coverage watermark? wait_for uses this instead of element membership
    /// because an observe only covers the frontmost app's AX tree: a
    /// background app's open dialog is absent from every element list yet
    /// still resolvable.
    func refResolvable(_ clean: String) -> Bool {
        refLock.lock()
        defer { refLock.unlock() }
        guard let ent = refCache[clean] else { return false }
        let seen = refSeenFrame[clean] ?? -1
        let wm = (ent.source == "ax" && ent.pid != nil)
            ? (refCacheAxFrameByPid[ent.pid!] ?? 0)
            : refCacheFullFrame
        return seen < 0 || seen >= wm
    }
    // Snapshot of the last full observe's ref->rect map for frame diffs.
    var prevElemRects: [String: CGRect] = [:]
    var frameSeq: Int = 0
    var lastFrameMs: Double = 0
    let startTime = Date()

    /// Content-addressed element identity. AX elements key on pid+axPath
    /// (survives moves/resizes); OCR/icon/fused elements key on source+role+
    /// label plus 8pt-quantized normalized geometry — a real move yields a
    /// fresh ref rather than a stale mapping to a different control.
    func stableRefId(for e: UIEntity) -> Int {
        let key: String
        if let pid = e.pid, let path = e.axPath, !path.isEmpty {
            key = "ax|\(pid)|\(path)"
        } else {
            func q(_ v: CGFloat) -> Int { Int((v / 0.004).rounded()) }
            let r = e.normRect
            key = "\(e.source)|\(e.role)|\(e.label)|\(q(r.origin.x)),\(q(r.origin.y)),\(q(r.width)),\(q(r.height))"
        }
        refLock.lock()
        defer { refLock.unlock() }
        if let n = refIdByKey[key] { return n }
        if refIdByKey.count > 20_000 {
            // Bound memory in long-lived sessions: drop the whole map. Old
            // refs then 404 instead of silently targeting the wrong control.
            refIdByKey.removeAll(keepingCapacity: true)
            refCache.removeAll(keepingCapacity: true)
            refSeenFrame.removeAll(keepingCapacity: true)
            refCacheAxFrameByPid.removeAll(keepingCapacity: true)
        }
        refSeq += 1
        refIdByKey[key] = refSeq
        return refSeq
    }

    func modelsLoadedDescription() -> [String] {
        var out: [String] = []
        if det640 != nil { out.append("OmniParserDetector(640,1280)") }
        if sigImg != nil { out.append("SigLIP2-Base(\(labels.count) baked + \(customIcons.count) custom)") }
        return out.isEmpty ? ["none (AX+OCR only — run scripts/setup_models.sh)"] : out
    }

    func modelsMissingDescription() -> [String] {
        var out: [String] = []
        if det640 == nil { out.append("OmniParserDetector.mlmodelc") }
        if sigImg == nil { out.append("SigLIP2Image.mlmodelc") }
        if sigImg != nil && labels.isEmpty { out.append("siglip2_labels.json/protos") }
        return out
    }

    func gridSummary(for bounds: CGRect? = nil) -> [String: Any] {
        let b = bounds ?? lastGridOriginBounds
        let cw = round((b.width / CGFloat(gridCols)) * 10) / 10
        let ch = round((b.height / CGFloat(gridRows)) * 10) / 10
        let mw = round((b.width / CGFloat(gridCols * microSub)) * 10) / 10
        let mh = round((b.height / CGFloat(gridRows * microSub)) * 10) / 10
        return [
            "cols": gridCols,
            "rows": gridRows,
            "micro_sub": microSub,
            "range": "A1..\(gridColToLetters(gridCols - 1))\(gridRows)",
            "cell_w_pt": cw,
            "cell_h_pt": ch,
            "micro_w_pt": mw,
            "micro_h_pt": mh,
        ]
    }

    func applyGridParams(_ params: [String: Any]) -> (cols: Int, rows: Int, microSub: Int) {
        var cols = gridCols
        var rows = gridRows
        var micro = microSub
        if let preset = (params["grid_preset"] as? String ?? params["preset"] as? String)?.lowercased() {
            switch preset {
            case "16x9", "16x9x4": (cols, rows, micro) = (16, 9, 4)
            case "24x14", "24x14x5": (cols, rows, micro) = (24, 14, 5)
            case "24x14x4": (cols, rows, micro) = (24, 14, 4)
            case "32x18", "32x18x4": (cols, rows, micro) = (32, 18, 4)
            case "32x18x5": (cols, rows, micro) = (32, 18, 5)
            default: break
            }
        }
        if let c = (params["grid_cols"] as? Int ?? params["cols"] as? Int) { cols = c }
        if let r = (params["grid_rows"] as? Int ?? params["rows"] as? Int) { rows = r }
        if let m = (params["micro_sub"] as? Int ?? params["micro"] as? Int) { micro = m }
        let clamped = clampGridDims(cols: cols, rows: rows, microSub: micro)
        gridCols = clamped.0
        gridRows = clamped.1
        microSub = clamped.2
        return clamped
    }

    init(modelsDir: String) throws {
        self.modelsDir = modelsDir
        let detURL = URL(fileURLWithPath: "\(modelsDir)/OmniParserDetector.mlmodelc").resolvingSymlinksInPath()
        let sigURL = URL(fileURLWithPath: "\(modelsDir)/SigLIP2Image.mlmodelc").resolvingSymlinksInPath()

        // Models are OPTIONAL: without them the daemon still serves AX + Vision OCR
        // observation and full actuation. Any RPC needing a missing model throws a
        // clear "install models" error instead of taking the whole engine down.
        let cfg640 = MLModelConfiguration(); cfg640.computeUnits = .all; cfg640.functionName = "detect_640"
        self.det640 = try? MLModel(contentsOf: detURL, configuration: cfg640)

        let cfgSig = MLModelConfiguration(); cfgSig.computeUnits = .all
        self.sigImg = try? MLModel(contentsOf: sigURL, configuration: cfgSig)

        if let metaData = try? Data(contentsOf: URL(fileURLWithPath: "\(modelsDir)/siglip2_labels.json")),
           let meta = try? JSONDecoder().decode(PrototypeMeta.self, from: metaData) {
            self.labels = meta.labels
            self.isNegative = meta.is_negative ?? Array(repeating: false, count: meta.count)
            self.hasVisual = meta.has_visual ?? Array(repeating: true, count: meta.count)
            self.logitScale = meta.logit_scale
            self.logitBias = meta.logit_bias
            self.visualAlpha = meta.visual_alpha
        } else {
            self.labels = []
            self.isNegative = []
            self.hasVisual = []
            self.logitScale = 1.0
            self.logitBias = 0.0
            self.visualAlpha = 0.6
        }

        func loadMatrix(_ path: String, rows: Int, cols: Int) throws -> [[Float]] {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            var out: [[Float]] = []
            out.reserveCapacity(rows)
            data.withUnsafeBytes { raw in
                let ptr = raw.bindMemory(to: Float.self)
                for r in 0..<rows {
                    let start = r * cols
                    out.append(Array(ptr[start..<(start + cols)]))
                }
            }
            return out
        }
        if !self.labels.isEmpty {
            let protoDim = (try? JSONDecoder().decode(PrototypeMeta.self, from: Data(contentsOf: URL(fileURLWithPath: "\(modelsDir)/siglip2_labels.json"))))?.dim ?? 768
            self.txtProtos = (try? loadMatrix("\(modelsDir)/siglip2_text_protos.bin", rows: self.labels.count, cols: protoDim)) ?? []
            self.visProtos = (try? loadMatrix("\(modelsDir)/siglip2_visual_protos.bin", rows: self.labels.count, cols: protoDim)) ?? []
        } else {
            self.txtProtos = []
            self.visProtos = []
        }
        self.loadCustomIcons()
    }

    func loadCustomIcons() {
        let url = URL(fileURLWithPath: DEFAULT_CUSTOM_ICONS_PATH)
        guard let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode([CustomIconProto].self, from: data) else {
            return
        }
        self.customIcons = decoded
    }

    func saveCustomIcons() throws {
        let url = URL(fileURLWithPath: DEFAULT_CUSTOM_ICONS_PATH)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let data = try JSONEncoder().encode(customIcons)
        try data.write(to: url)
    }

    func teachIcon(_ params: [String: Any]) throws -> [String: Any] {
        let t0 = nowMs()
        guard let rawLabel = params["label"] as? String else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "teach_icon requires 'label'"])
        }
        let label = rawLabel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !label.isEmpty else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "teach_icon 'label' cannot be empty"])
        }

        // Resolve logical target crop rectangle from ref, cell, box, or (x, y)
        var logicalRect: CGRect? = nil
        if let rawRef = params["ref"] as? String, !rawRef.isEmpty {
            let clean = rawRef.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "^@", with: "", options: .regularExpression)
            refLock.lock()
            let entOpt = refCache[clean]
            let axWm: Int = (entOpt?.source == "ax" && entOpt?.pid != nil)
                ? (refCacheAxFrameByPid[entOpt!.pid!] ?? 0)
                : refCacheFullFrame
            let entStale = (refSeenFrame[clean] ?? 0) < axWm
            refLock.unlock()
            guard let ent = entOpt else {
                throw NSError(domain: "MacCUA", code: 404, userInfo: [NSLocalizedDescriptionKey: "Ref '@\(clean)' not found — run observe first"])
            }
            if entStale {
                throw NSError(domain: "MacCUA", code: 410, userInfo: [NSLocalizedDescriptionKey: "Ref '@\(clean)' target is no longer on screen — re-observe for a fresh ref"])
            }
            logicalRect = ent.screenRect
        } else if let cellStr = params["cell"] as? String, !cellStr.isEmpty {
            guard let r = parseGridCellRect(cellStr, within: lastGridOriginBounds, cols: gridCols, rows: gridRows, microSub: microSub) else {
                throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "Invalid cell '\(cellStr)'"])
            }
            logicalRect = r
        } else if let box = params["box"] as? [String: Any],
                  let bx = (box["x"] as? NSNumber)?.doubleValue,
                  let by = (box["y"] as? NSNumber)?.doubleValue,
                  let bw = (box["w"] as? NSNumber)?.doubleValue,
                  let bh = (box["h"] as? NSNumber)?.doubleValue {
            logicalRect = CGRect(x: bx, y: by, width: max(8, bw), height: max(8, bh))
        } else if let xNum = params["x"] as? NSNumber, let yNum = params["y"] as? NSNumber {
            let sz = max(12.0, (params["size"] as? NSNumber)?.doubleValue ?? 40.0)
            logicalRect = CGRect(x: xNum.doubleValue - sz / 2.0, y: yNum.doubleValue - sz / 2.0, width: sz, height: sz)
        }
        guard let targetRect = logicalRect else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "teach_icon requires 'ref', 'cell', 'box', or 'x'+'y'"])
        }

        // Grab native 4K frame from zero-copy SCStream (fallback to one-shot)
        let cap: CaptureResult
        if let live = screenStream.grabLatest(maxPixelWidth: nil) {
            cap = live
        } else {
            cap = try captureScreenSCK(displayIndex: screenStream.displayIndex, maxPixelWidth: nil)
        }
        let b = cap.logicalBounds
        let nx = min(0.999, max(0.0, (targetRect.origin.x - b.origin.x) / max(1, b.width)))
        let ny = min(0.999, max(0.0, (targetRect.origin.y - b.origin.y) / max(1, b.height)))
        let nw = min(1.0 - nx, max(0.002, targetRect.width / max(1, b.width)))
        let nh = min(1.0 - ny, max(0.002, targetRect.height / max(1, b.height)))
        let pxRect = CGRect(
            x: nx * CGFloat(cap.image.width),
            y: ny * CGFloat(cap.image.height),
            width: max(8, nw * CGFloat(cap.image.width)),
            height: max(8, nh * CGFloat(cap.image.height))
        )
        guard let crop = cap.image.cropping(to: pxRect) else {
            throw NSError(domain: "MacCUA", code: 500, userInfo: [NSLocalizedDescriptionKey: "Failed to crop target region"])
        }
        let emb = try embedSigLIP(crop)
        let id = "ci_\(Int(Date().timeIntervalSince1970 * 1000))_\(customIcons.count + 1)"
        let proto = CustomIconProto(
            id: id,
            label: label,
            embedding: emb,
            created_at: ISO8601DateFormatter().string(from: Date()),
            box_w: Int(round(targetRect.width)),
            box_h: Int(round(targetRect.height))
        )
        customIcons.append(proto)
        try saveCustomIcons()
        observeLock.lock()
        cropCache.removeAll(keepingCapacity: true)
        tileCache.removeAll(keepingCapacity: true)
        observeLock.unlock()
        return [
            "ok": true,
            "id": id,
            "label": label,
            "crop_px": [crop.width, crop.height],
            "total_custom": customIcons.count,
            "elapsed_ms": round((nowMs() - t0) * 10) / 10,
        ]
    }

    func listCustomIcons() -> [String: Any] {
        let items: [[String: Any]] = customIcons.map {
            ["id": $0.id, "label": $0.label, "created_at": $0.created_at, "box_w": $0.box_w, "box_h": $0.box_h]
        }
        return ["path": DEFAULT_CUSTOM_ICONS_PATH, "count": items.count, "icons": items]
    }

    func deleteCustomIcon(_ params: [String: Any]) throws -> [String: Any] {
        let before = customIcons.count
        if let id = params["id"] as? String, !id.isEmpty {
            customIcons.removeAll { $0.id == id }
        } else if let lbl = params["label"] as? String, !lbl.isEmpty {
            customIcons.removeAll { $0.label.lowercased() == lbl.lowercased() }
        } else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "delete_custom_icon requires 'id' or 'label'"])
        }
        try saveCustomIcons()
        observeLock.lock()
        cropCache.removeAll(keepingCapacity: true)
        tileCache.removeAll(keepingCapacity: true)
        observeLock.unlock()
        return ["ok": true, "removed": before - customIcons.count, "remaining": customIcons.count]
    }

    func embedSigLIP(_ img: CGImage) throws -> [Float] {
        guard let sigImg = self.sigImg else {
            throw NSError(domain: "MacCUA", code: 503, userInfo: [NSLocalizedDescriptionKey: "SigLIP2Image.mlmodelc not installed in models/ — run scripts/setup_models.sh"])
        }
        let size = 256
        var bytes = [UInt8](repeating: 0, count: size * size * 4)
        bytes.withUnsafeMutableBytes { ptr in
            let ctx = CGContext(
                data: ptr.baseAddress, width: size, height: size,
                bitsPerComponent: 8, bytesPerRow: size * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            )!
            ctx.interpolationQuality = .high
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: size, height: size))
        }
        let arr = try MLMultiArray(shape: [1, 3, 256, 256], dataType: .float32)
        let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: 3 * 256 * 256)
        let plane = 256 * 256
        let scale: Float = 2.0 / 255.0
        for i in 0..<plane {
            let b = i * 4
            ptr[i] = Float(bytes[b]) * scale - 1.0
            ptr[plane + i] = Float(bytes[b + 1]) * scale - 1.0
            ptr[2 * plane + i] = Float(bytes[b + 2]) * scale - 1.0
        }
        let out = try sigImg.prediction(from: MLDictionaryFeatureProvider(dictionary: ["pixel_values": arr]))
        let ma = out.featureValue(for: "image_embeds")!.multiArrayValue!
        var vec = [Float](repeating: 0, count: ma.count)
        let op = ma.dataPointer.bindMemory(to: Float.self, capacity: ma.count)
        for i in 0..<ma.count { vec[i] = op[i] }
        return l2Normalize(vec)
    }

    func classifyIcon(_ crop: CGImage) throws -> (res: IconClassResult, cacheHit: Bool) {
        let hash = fnv1aCropHash(crop)
        if let hit = cropCache[hash] {
            return (hit, true)
        }
        let emb = try embedSigLIP(crop)

        // 1. Check user-taught custom visual prototypes first (exact few-shot match on 3rd-party/web icons)
        if !customIcons.isEmpty {
            var bestCustomIdx = -1
            var bestCustomCos: Float = -1.0
            for (ci, entry) in customIcons.enumerated() {
                let sim = dotProduct(emb, entry.embedding)
                if sim > bestCustomCos {
                    bestCustomCos = sim
                    bestCustomIdx = ci
                }
            }
            if bestCustomIdx >= 0 && bestCustomCos >= 0.83 {
                let prob = min(0.999, max(0.60, (bestCustomCos - 0.50) * 2.0))
                let res = IconClassResult(
                    label: customIcons[bestCustomIdx].label,
                    prob: prob,
                    rejected: false,
                    rejectReason: "",
                    emb: emb
                )
                if cropCache.count > 2048 { cropCache.removeAll(keepingCapacity: true) }
                cropCache[hash] = res
                return (res, false)
            }
        }

        guard !labels.isEmpty, labels.count == txtProtos.count, labels.count == visProtos.count else {
            throw NSError(domain: "MacCUA", code: 503, userInfo: [NSLocalizedDescriptionKey: "SigLIP2 prototype bank missing (siglip2_labels.json / *_protos.bin) — icon classification unavailable"])
        }
        var bestPosIdx = 0
        var bestPosScore: Float = -1e9
        var bestPosTxtDot: Float = -1e9
        var bestNegTxtDot: Float = -1e9
        var bestNegLabel = ""

        for i in 0..<labels.count {
            let sTxt = dotProduct(emb, txtProtos[i])
            if isNegative[i] {
                if sTxt > bestNegTxtDot {
                    bestNegTxtDot = sTxt
                    bestNegLabel = labels[i]
                }
            } else {
                let sVis = hasVisual[i] ? dotProduct(emb, visProtos[i]) : sTxt
                let fused = (1.0 - visualAlpha) * sTxt + visualAlpha * sVis
                if fused > bestPosScore {
                    bestPosScore = fused
                    bestPosTxtDot = sTxt
                    bestPosIdx = i
                }
            }
        }
        // Calibrated SigLIP2 probability on best positive icon + explicit negative-class rejection gate
        let prob = 1.0 / (1.0 + exp(-(bestPosTxtDot * logitScale + logitBias)))
        let negWins = bestNegTxtDot >= (bestPosTxtDot - 0.004)
        let res = IconClassResult(
            label: labels[bestPosIdx],
            prob: prob,
            rejected: negWins,
            rejectReason: negWins ? bestNegLabel : "",
            emb: emb
        )
        if cropCache.count > 2048 { cropCache.removeAll(keepingCapacity: true) }
        cropCache[hash] = res
        return (res, false)
    }

    func getDet1280() throws -> MLModel {
        if let m = det1280 { return m }
        let detURL = URL(fileURLWithPath: "\(modelsDir)/OmniParserDetector.mlmodelc").resolvingSymlinksInPath()
        let cfg = MLModelConfiguration(); cfg.computeUnits = .all; cfg.functionName = "detect_1280"
        let m = try MLModel(contentsOf: detURL, configuration: cfg)
        det1280 = m
        return m
    }

    func runDetector(_ img: CGImage, dense: Bool, confThresh: Float = 0.08) throws -> [(CGRect, Float)] {
        guard let detBase = self.det640 else {
            throw NSError(domain: "MacCUA", code: 503, userInfo: [NSLocalizedDescriptionKey: "OmniParserDetector.mlmodelc not installed in models/ — run scripts/setup_models.sh"])
        }
        let size = dense ? 1280 : 640
        let model = dense ? try getDet1280() : detBase
        let origW = Float(img.width), origH = Float(img.height)
        let fSize = Float(size)
        let scale = min(fSize / origW, fSize / origH)
        let newW = Int(round(origW * scale)), newH = Int(round(origH * scale))
        let padX = (size - newW) / 2, padY = (size - newH) / 2

        var bytes = [UInt8](repeating: 114, count: size * size * 4)
        bytes.withUnsafeMutableBytes { ptr in
            let ctx = CGContext(
                data: ptr.baseAddress, width: size, height: size,
                bitsPerComponent: 8, bytesPerRow: size * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            )!
            ctx.setFillColor(red: 114.0/255.0, green: 114.0/255.0, blue: 114.0/255.0, alpha: 1.0)
            ctx.fill(CGRect(x: 0, y: 0, width: size, height: size))
            ctx.interpolationQuality = .medium
            ctx.draw(img, in: CGRect(x: padX, y: size - padY - newH, width: newW, height: newH))
        }

        let arr = try MLMultiArray(shape: [1, 3, NSNumber(value: size), NSNumber(value: size)], dataType: .float16)
        let st = arr.strides.map { $0.intValue }
        let sC = st[1], sH = st[2], sW = st[3]
        let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: max(arr.count, 3 * sC + size * sH))
        let inv255: Float = 1.0 / 255.0
        for y in 0..<size {
            let rowOff = y * sH
            let byteRow = y * size * 4
            for x in 0..<size {
                let b = byteRow + x * 4
                let off = rowOff + x * sW
                ptr[0 * sC + off] = Float16(Float(bytes[b]) * inv255)
                ptr[1 * sC + off] = Float16(Float(bytes[b + 1]) * inv255)
                ptr[2 * sC + off] = Float16(Float(bytes[b + 2]) * inv255)
            }
        }

        let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": arr]))
        let pred = out.featureValue(for: "predictions")!.multiArrayValue!
        let pShape = pred.shape.map { $0.intValue }
        let pSt = pred.strides.map { $0.intValue }
        let cols = pShape[3]
        let psC = pSt[1], psH = pSt[2], psW = pSt[3]
        let pPtr = pred.dataPointer.bindMemory(to: Float16.self, capacity: max(pred.count, 5 * psC + pShape[2] * psH))

        let logitThresh = log(confThresh / (1.0 - confThresh))
        var cands: [(CGRect, Float)] = []
        cands.reserveCapacity(256)
        var anchorIdx = 0
        for stride in [8, 16, 32] {
            let grid = size / stride
            let s = Float(stride)
            for gy in 0..<grid {
                let cy = (Float(gy) + 0.5) * s
                for gx in 0..<grid {
                    let r = anchorIdx / cols
                    let c = anchorIdx % cols
                    anchorIdx += 1
                    let off = r * psH + c * psW
                    let logit = Float(pPtr[0 * psC + off])
                    if logit <= logitThresh { continue }
                    let score = 1.0 / (1.0 + exp(-logit))
                    let l = Float(pPtr[1 * psC + off]) * s
                    let t = Float(pPtr[2 * psC + off]) * s
                    let rr = Float(pPtr[3 * psC + off]) * s
                    let bb = Float(pPtr[4 * psC + off]) * s
                    let cx = (Float(gx) + 0.5) * s
                    let x1 = max(0, min(1, ((cx - l) - Float(padX)) / scale / origW))
                    let y1 = max(0, min(1, ((cy - t) - Float(padY)) / scale / origH))
                    let x2 = max(0, min(1, ((cx + rr) - Float(padX)) / scale / origW))
                    let y2 = max(0, min(1, ((cy + bb) - Float(padY)) / scale / origH))
                    if (x2 - x1) < 0.004 || (y2 - y1) < 0.004 { continue }
                    cands.append((CGRect(x: CGFloat(x1), y: CGFloat(y1), width: CGFloat(x2 - x1), height: CGFloat(y2 - y1)), score))
                }
            }
        }
        cands.sort { $0.1 > $1.1 }
        var kept: [(CGRect, Float)] = []
        for item in cands {
            if kept.count >= 200 { break }
            if !kept.contains(where: { rectIoU($0.0, item.0) > 0.15 }) {
                kept.append(item)
            }
        }
        return kept
    }

    func runVisionOCR(_ img: CGImage, accurate: Bool) -> [(CGRect, String, Float)] {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = accurate ? .accurate : .fast
        req.usesLanguageCorrection = false
        req.minimumTextHeight = 0.004
        let handler = VNImageRequestHandler(cgImage: img, options: [:])
        try? handler.perform([req])
        var out: [(CGRect, String, Float)] = []
        for obs in req.results ?? [] {
            guard let top = obs.topCandidates(1).first else { continue }
            let bb = obs.boundingBox
            let rect = CGRect(x: bb.origin.x, y: 1.0 - bb.origin.y - bb.size.height, width: bb.size.width, height: bb.size.height)
            out.append((rect, top.string, top.confidence))
        }
        return out
    }

    func runAX(appQuery: String?, bounds: CGRect, maxElements: Int = 180) -> (entities: [UIEntity], cacheHit: Bool) {
        guard AXIsProcessTrusted(), let app = findApp(query: appQuery) else { return ([], false) }
        let pid = app.processIdentifier
        if let cached = axTracker.getCached(pid: pid, bounds: bounds) {
            return (cached, true)
        }
        let root = axAppElement(pid)
        let interactiveRoles: Set<String> = [
            "AXButton", "AXLink", "AXTextField", "AXTextArea", "AXSecureTextField",
            "AXSearchField", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXComboBox",
            "AXMenuButton", "AXMenuItem", "AXTab", "AXSlider", "AXSwitch",
        ]
        var list: [UIEntity] = []

        func visit(_ el: AXUIElement, path: [Int], depth: Int) {
            if depth > 9 || list.count >= maxElements { return }
            let role = axString(el, kAXRoleAttribute)
            let title = axString(el, kAXTitleAttribute).trimmingCharacters(in: .whitespacesAndNewlines)
            let desc = axString(el, kAXDescriptionAttribute).trimmingCharacters(in: .whitespacesAndNewlines)
            let val = String(axString(el, kAXValueAttribute).trimmingCharacters(in: .whitespacesAndNewlines).prefix(120))
            let actions = axActions(el)
            if let frame = axFrame(el), !path.isEmpty {
                let lbl = !title.isEmpty ? title : (!desc.isEmpty ? desc : val)
                let isInter = interactiveRoles.contains(role) || actions.contains("AXPress") || actions.contains("AXConfirm")
                if isInter || (!lbl.isEmpty && (role == "AXStaticText" || role == "AXHeading" || role == "AXWindow")) {
                    let nx = (frame.origin.x - bounds.origin.x) / max(1, bounds.width)
                    let ny = (frame.origin.y - bounds.origin.y) / max(1, bounds.height)
                    let nw = frame.width / max(1, bounds.width)
                    let nh = frame.height / max(1, bounds.height)
                    if nx >= -0.05 && ny >= -0.05 && nx <= 1.05 && ny <= 1.05 {
                        list.append(UIEntity(
                            ref: "", source: "ax", role: role, label: lbl, value: val, conf: 1.0,
                            normRect: CGRect(x: max(0, nx), y: max(0, ny), width: min(1, nw), height: min(1, nh)),
                            screenRect: frame, pid: pid, axPath: path.map(String.init).joined(separator: "."),
                            actions: actions, embedding: nil
                        ))
                    }
                }
            }
            if depth < 9 && list.count < maxElements {
                for (idx, child) in axChildren(el).enumerated() {
                    if list.count >= maxElements { break }
                    visit(child, path: path + [idx], depth: depth + 1)
                }
            }
        }
        visit(root, path: [], depth: 0)
        axTracker.store(pid: pid, bounds: bounds, entities: list)
        return (list, false)
    }

    func runTiledPerception(_ cg: CGImage, accurateOCR: Bool) -> (det: [(CGRect, Float)], ocr: [(CGRect, String, Float)], tileMeta: [[String: Any]], dirtyCount: Int) {
        // 2x2 overlapping grid (4% overlap) with per-tile perceptual hash caching.
        // Only dirty tiles run OmniParserDetector(640) + Apple Vision OCR; unchanged tiles cost 0ms!
        let overlap: CGFloat = 0.04
        let tileNormRects: [(Int, Int, Int, CGRect)] = [
            (0, 0, 0, CGRect(x: 0.0, y: 0.0, width: 0.5 + overlap, height: 0.5 + overlap)),
            (1, 1, 0, CGRect(x: 0.5 - overlap, y: 0.0, width: 0.5 + overlap, height: 0.5 + overlap)),
            (2, 0, 1, CGRect(x: 0.0, y: 0.5 - overlap, width: 0.5 + overlap, height: 0.5 + overlap)),
            (3, 1, 1, CGRect(x: 0.5 - overlap, y: 0.5 - overlap, width: 0.5 + overlap, height: 0.5 + overlap)),
        ]

        var allDet: [(CGRect, Float)] = []
        var allOCR: [(CGRect, String, Float)] = []
        var tileMeta: [[String: Any]] = []
        var dirtyCount = 0

        for (tid, tc, tr, nr) in tileNormRects {
            let pxRect = CGRect(
                x: nr.origin.x * CGFloat(cg.width),
                y: nr.origin.y * CGFloat(cg.height),
                width: nr.width * CGFloat(cg.width),
                height: nr.height * CGFloat(cg.height)
            )
            guard let tileImg = cg.cropping(to: pxRect) else { continue }
            let h = fnv1aTileHash(tileImg)
            if let cached = tileCache[tid], cached.hash == h {
                allDet.append(contentsOf: cached.det)
                allOCR.append(contentsOf: cached.ocr)
                tileMeta.append(["id": tid, "col": tc, "row": tr, "dirty": false, "det": cached.det.count, "ocr": cached.ocr.count])
                continue
            }

            dirtyCount += 1
            // Run OCR + Detector concurrently for this dirty tile
            let g = DispatchGroup()
            var tDetLocal: [(CGRect, Float)] = []
            var tOCRLocal: [(CGRect, String, Float)] = []
            g.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                tOCRLocal = self.runVisionOCR(tileImg, accurate: accurateOCR)
                g.leave()
            }
            g.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                tDetLocal = (try? self.runDetector(tileImg, dense: false)) ?? []
                g.leave()
            }
            g.wait()

            // Map tile-local [0..1] rects back into full-frame [0..1] coordinates
            let mappedDet: [(CGRect, Float)] = tDetLocal.map { (r, conf) in
                let gr = CGRect(
                    x: nr.origin.x + r.origin.x * nr.width,
                    y: nr.origin.y + r.origin.y * nr.height,
                    width: r.width * nr.width,
                    height: r.height * nr.height
                )
                return (gr, conf)
            }
            let mappedOCR: [(CGRect, String, Float)] = tOCRLocal.map { (r, txt, conf) in
                let gr = CGRect(
                    x: nr.origin.x + r.origin.x * nr.width,
                    y: nr.origin.y + r.origin.y * nr.height,
                    width: r.width * nr.width,
                    height: r.height * nr.height
                )
                return (gr, txt, conf)
            }

            tileCache[tid] = TileCacheEntry(hash: h, det: mappedDet, ocr: mappedOCR)
            allDet.append(contentsOf: mappedDet)
            allOCR.append(contentsOf: mappedOCR)
            tileMeta.append(["id": tid, "col": tc, "row": tr, "dirty": true, "det": mappedDet.count, "ocr": mappedOCR.count])
        }

        // Global NMS across overlapping tile boundaries
        allDet.sort { $0.1 > $1.1 }
        var dedupDet: [(CGRect, Float)] = []
        for item in allDet {
            if dedupDet.count >= 250 { break }
            if !dedupDet.contains(where: { rectIoU($0.0, item.0) > 0.25 }) {
                dedupDet.append(item)
            }
        }
        var dedupOCR: [(CGRect, String, Float)] = []
        for item in allOCR {
            if !dedupOCR.contains(where: { rectIoU($0.0, item.0) > 0.55 }) {
                dedupOCR.append(item)
            }
        }
        return (dedupDet, dedupOCR, tileMeta, dirtyCount)
    }

    /// Lock-free background observation encoder for ShadowRecorder (never mutates live observe caches).
    func buildRecordedStep(
        stepIndex: Int,
        relTsMs: Double,
        pixelBuffer: CVPixelBuffer,
        bounds: CGRect,
        event: RawRecordedEvent,
        gridCols: Int,
        gridRows: Int,
        microSub: Int,
        saveImagePath: String?
    ) -> [String: Any]? {
        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        let cg: CGImage
        if srcW > 1920 {
            let th = max(1, Int(round(Double(srcH) * 1920.0 / Double(srcW))))
            guard let scaled = resizePixelBufferMetal(pixelBuffer, targetW: 1920, targetH: th) else { return nil }
            cg = scaled
        } else {
            var cgOut: CGImage?
            guard VTCreateCGImageFromCVPixelBuffer(pixelBuffer, options: nil, imageOut: &cgOut) == noErr, let out = cgOut else { return nil }
            cg = out
        }

        if let sp = saveImagePath {
            let thumb = cg.width > 960 ? resizeCGImage(cg, width: 960, height: max(1, Int(Double(cg.height) * 960.0 / Double(cg.width)))) : cg
            _ = try? savePNG(thumb, to: sp)
        }

        let group = DispatchGroup()
        var axList: [UIEntity] = []
        var ocrRaw: [(CGRect, String, Float)] = []
        var detRaw: [(CGRect, Float)] = []
        var stateEmb: [Float] = []

        group.enter()
        DispatchQueue.global(qos: .utility).async {
            axList = self.runAX(appQuery: nil, bounds: bounds).entities
            group.leave()
        }
        group.enter()
        DispatchQueue.global(qos: .utility).async {
            ocrRaw = self.runVisionOCR(cg, accurate: false)
            group.leave()
        }
        group.enter()
        DispatchQueue.global(qos: .utility).async {
            detRaw = (try? self.runDetector(cg, dense: false)) ?? []
            group.leave()
        }
        group.enter()
        DispatchQueue.global(qos: .utility).async {
            stateEmb = (try? self.embedSigLIP(cg)) ?? []
            group.leave()
        }
        group.wait()

        // Fast fusion (AX + OCR + Detector boxes) -> [gridRows][gridCols][9]
        var fused: [UIEntity] = axList
        for (nr, text, conf) in ocrRaw {
            let sr = CGRect(
                x: bounds.origin.x + nr.origin.x * bounds.width,
                y: bounds.origin.y + nr.origin.y * bounds.height,
                width: nr.width * bounds.width,
                height: nr.height * bounds.height
            )
            if !fused.contains(where: { rectIoU($0.normRect, nr) > 0.45 && !$0.label.isEmpty }) {
                fused.append(UIEntity(
                    ref: "", source: "ocr", role: "Text", label: text, value: "", conf: conf,
                    normRect: nr, screenRect: sr, pid: nil, axPath: nil, actions: [], embedding: nil
                ))
            }
        }
        for (nr, conf) in detRaw {
            if let idx = fused.firstIndex(where: { rectIoU($0.normRect, nr) > 0.20 }) {
                if fused[idx].source == "ocr" { fused[idx].source = "fused" }
            } else if nr.width < 0.16 && nr.height < 0.16 {
                let sr = CGRect(
                    x: bounds.origin.x + nr.origin.x * bounds.width,
                    y: bounds.origin.y + nr.origin.y * bounds.height,
                    width: nr.width * bounds.width,
                    height: nr.height * bounds.height
                )
                fused.append(UIEntity(
                    ref: "", source: "icon", role: "IconButton", label: "widget", value: "", conf: conf,
                    normRect: nr, screenRect: sr, pid: nil, axPath: nil, actions: [], embedding: nil
                ))
            }
        }

        var gridTensor = Array(repeating: Array(repeating: [Float](repeating: 0, count: 11), count: gridCols), count: gridRows)
        var matchedEnt: UIEntity? = nil
        var bestArea = CGFloat.greatestFiniteMagnitude
        let evPt = CGPoint(x: event.x, y: event.y)

        for i in 0..<fused.count {
            fused[i].ref = "u\(stableRefId(for: fused[i]))"
            let nmx = min(0.9999, max(0.0, fused[i].normRect.midX))
            let nmy = min(0.9999, max(0.0, fused[i].normRect.midY))
            let gc = min(gridCols - 1, max(0, Int(floor(nmx * CGFloat(gridCols)))))
            let gr = min(gridRows - 1, max(0, Int(floor(nmy * CGFloat(gridRows)))))
            let srcIdx: Int = fused[i].source == "ax" ? 0 : (fused[i].source == "ocr" ? 1 : (fused[i].source == "icon" ? 2 : 3))
            gridTensor[gr][gc][srcIdx] = 1.0
            gridTensor[gr][gc][5] += 1.0
            if fused[i].conf >= gridTensor[gr][gc][4] {
                gridTensor[gr][gc][4] = fused[i].conf
                gridTensor[gr][gc][6] = Float(roleClassIndex(fused[i].role)) / 16.0
                gridTensor[gr][gc][7] = Float(nmx * CGFloat(gridCols) - CGFloat(gc))
                gridTensor[gr][gc][8] = Float(nmy * CGFloat(gridRows) - CGFloat(gr))
                gridTensor[gr][gc][9] = Float(labelHashNorm(fused[i].label))
                gridTensor[gr][gc][10] = Float(min(1.0, fused[i].normRect.width * fused[i].normRect.height))
            }
            if fused[i].screenRect.insetBy(dx: -4, dy: -4).contains(evPt) {
                let area = fused[i].screenRect.width * fused[i].screenRect.height
                if area < bestArea { bestArea = area; matchedEnt = fused[i] }
            }
        }

        // Exact symbolic cell + continuous (dx, dy) + micro_cell for ground-truth action
        let nx = min(0.9999, max(0.0, (CGFloat(event.x) - bounds.origin.x) / max(1, bounds.width)))
        let ny = min(0.9999, max(0.0, (CGFloat(event.y) - bounds.origin.y) / max(1, bounds.height)))
        let fx = nx * CGFloat(gridCols)
        let fy = ny * CGFloat(gridRows)
        let colIdx = min(gridCols - 1, max(0, Int(floor(fx))))
        let rowIdx = min(gridRows - 1, max(0, Int(floor(fy))))
        let cellDx = min(1.0, max(0.0, Double(fx - CGFloat(colIdx))))
        let cellDy = min(1.0, max(0.0, Double(fy - CGFloat(rowIdx))))
        let cellName = "\(gridColToLetters(colIdx))\(rowIdx + 1)"
        let mCol = min(microSub - 1, max(0, Int(floor(cellDx * Double(microSub)))))
        let mRow = min(microSub - 1, max(0, Int(floor(cellDy * Double(microSub)))))
        let microCell = "\(cellName).\(mRow * microSub + mCol + 1)"

        let front = NSWorkspace.shared.frontmostApplication
        let roundedEmb: [Double] = stateEmb.map { round(Double($0) * 100000.0) / 100000.0 }
        let roundedGrid: [[[Double]]] = gridTensor.map { row in
            row.map { cell in cell.map { round(Double($0) * 1000.0) / 1000.0 } }
        }

        var actionDict: [String: Any] = [
            "type": event.type,
            "x": Int(round(event.x)),
            "y": Int(round(event.y)),
            "norm_x": round(Double(nx) * 10000.0) / 10000.0,
            "norm_y": round(Double(ny) * 10000.0) / 10000.0,
            "cell": cellName,
            "micro_cell": microCell,
            "cell_col": colIdx,
            "cell_row": rowIdx,
            "cell_id": rowIdx * gridCols + colIdx,
            "cell_dx": round(cellDx * 10000.0) / 10000.0,
            "cell_dy": round(cellDy * 10000.0) / 10000.0,
            "target_ref": matchedEnt?.ref ?? "",
            "target_label": matchedEnt?.label ?? "",
            "target_source": matchedEnt?.source ?? "",
            "modifiers": event.modifiers,
        ]
        if event.type == "key" {
            actionDict["key_code"] = event.keyCode
            actionDict["key_name"] = event.keyName
            actionDict["char"] = event.char
        } else if event.type == "scroll" {
            actionDict["scroll_dx"] = event.scrollDx
            actionDict["scroll_dy"] = event.scrollDy
        }

        var step: [String: Any] = [
            "step": stepIndex,
            "ts_ms": round(relTsMs * 10) / 10,
            "app": front?.localizedName ?? "",
            "bundle_id": front?.bundleIdentifier ?? "",
            "bounds": ["x": Int(bounds.origin.x), "y": Int(bounds.origin.y), "w": Int(bounds.width), "h": Int(bounds.height)],
            "grid": ["cols": gridCols, "rows": gridRows, "micro_sub": microSub],
            "element_count": fused.count,
            "action": actionDict,
            "state_embedding": roundedEmb,
            "grid_tensor_shape": [gridRows, gridCols, 11],
            "grid_tensor": roundedGrid,
        ]
        if let sp = saveImagePath {
            step["image"] = URL(fileURLWithPath: sp).lastPathComponent
        }
        return step
    }

    // Stable ML feature vocab for grid_tensor channel 6. Order is the wire
    // contract — append only, never reorder (checkpoints encode indices).
    static let roleClasses: [String] = [
        "button", "checkbox", "combobox", "dialog", "image", "link", "list",
        "menu", "menuitem", "radio", "scrollbar", "slider", "statictext",
        "tab", "textfield", "window",
    ]
    func roleClassIndex(_ role: String) -> Int {
        let r = role.lowercased()
        for (i, c) in ANEFuseEngine.roleClasses.enumerated() where r.contains(c) {
            return i
        }
        return ANEFuseEngine.roleClasses.count // "other" bucket
    }
    /// Deterministic label hash in [0,1] — FNV-1a, NOT Swift's per-process
    /// randomized hash(), so episodes recorded on different boots agree.
    func labelHashNorm(_ label: String) -> Float {
        var h: UInt64 = 1469598103934665603
        for b in label.lowercased().utf8 {
            h ^= UInt64(b); h = h &* 1099511628211
        }
        return Float(h % 1024) / 1023.0
    }

    // observe() mutates shared scene state (refCache, tileCache,
    // lastStateEmb, frameSeq). Internal callers (batch sub-ops, wait_for
    // polls, recorder) bypass the socket lane locks, so observe serializes
    // itself — two observes can never interleave state writes.
    let observeLock = NSLock()

    func observe(_ params: [String: Any]) throws -> [String: Any] {
        observeLock.lock()
        defer { observeLock.unlock() }
        let tAll0 = nowMs()
        let mode = (params["mode"] as? String ?? "fast").lowercased()
        let appQuery = params["app"] as? String
        let windowId = params["window_id"] as? Int
        let reqDisplayIdx = params["display_index"] as? Int
        let zoomCell = (params["cell"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let classifyIcons = (params["classify_icons"] as? Bool) ?? true
        let includeUnlabeled = (params["include_unlabeled"] as? Bool) ?? false
        let maxIcons = (params["max_icons"] as? Int) ?? (mode == "tiled" ? 80 : 30)
        let minIconProb = Float((params["min_icon_prob"] as? Double) ?? 0.28)
        let includeEmbeddings = (params["include_embeddings"] as? Bool) ?? false
        let includeGridTensor = (params["include_grid_tensor"] as? Bool) ?? false
        let includeStateHash = (params["include_state_hash"] as? Bool) ?? true
        let saveShotPath = params["save_screenshot"] as? String
        let (effCols, effRows, effMicro) = applyGridParams(params)

        if let aq = appQuery { try checkAppPolicy(name: aq, bundleId: aq) }
        else { _ = try checkFrontmostPolicy() }

        let targetDispIdx = reqDisplayIdx ?? screenStream.displayIndex
        if let rd = reqDisplayIdx, rd != screenStream.displayIndex {
            screenStream.start(displayIndex: rd)
        }

        let scrBounds = NSScreen.screens.first?.frame ?? CGRect(x: 0, y: 0, width: 1920, height: 1080)
        var capResult: CaptureResult? = nil
        var tCap: Double = 0
        var activeZoomCell: String? = nil

        if mode != "ax_only" {
            let tc0 = nowMs()
            // Capture full 4K for dense/tiled/zoom so crops stay native Retina sharp; 1920px wide (Metal GPU) for fast/accurate
            let needs4K = (mode == "dense" || mode == "tiled" || (zoomCell != nil && !zoomCell!.isEmpty))
            let maxW: Int? = needs4K ? nil : 1920
            var cap: CaptureResult
            // Prefer zero-copy SCStream ring buffer (<2ms!) for full-display / cell-zoom captures;
            // fall back to one-shot SCScreenshotManager for specific occluded app/window or display-switch transition.
            if (appQuery == nil || appQuery!.isEmpty) && windowId == nil && targetDispIdx == screenStream.displayIndex,
               let live = screenStream.grabLatest(maxPixelWidth: maxW) {
                cap = live
            } else {
                cap = try captureScreenSCK(appQuery: appQuery, windowId: windowId, displayIndex: targetDispIdx, maxPixelWidth: maxW)
            }
            lastGridOriginBounds = cap.logicalBounds

            // Optional coarse-to-fine cell zoom (e.g. cell: "J5" -> 5x5 micro-grid J5.1..J5.25)
            if let zc = zoomCell, !zc.isEmpty,
               let cellLogical = parseGridCellRect(zc, within: cap.logicalBounds, cols: effCols, rows: effRows, microSub: effMicro) {
                let nx = (cellLogical.origin.x - cap.logicalBounds.origin.x) / max(1, cap.logicalBounds.width)
                let ny = (cellLogical.origin.y - cap.logicalBounds.origin.y) / max(1, cap.logicalBounds.height)
                let nw = cellLogical.width / max(1, cap.logicalBounds.width)
                let nh = cellLogical.height / max(1, cap.logicalBounds.height)
                let pxRect = CGRect(
                    x: nx * CGFloat(cap.image.width),
                    y: ny * CGFloat(cap.image.height),
                    width: max(16, nw * CGFloat(cap.image.width)),
                    height: max(16, nh * CGFloat(cap.image.height))
                )
                if let cropped = cap.image.cropping(to: pxRect) {
                    cap = CaptureResult(image: cropped, logicalBounds: cellLogical, source: cap.source)
                    activeZoomCell = zc.uppercased()
                }
            }
            capResult = cap
            tCap = nowMs() - tc0
            if let sp = saveShotPath {
                // Save studio preview asynchronously? Keep sync so /api/frame is immediately ready,
                // downscaling 4K->1920px if needed for crisp low-latency PNG write.
                let outImg = cap.image.width > 1920 ? resizeCGImage(cap.image, width: 1920, height: max(1, Int(Double(cap.image.height) * 1920.0 / Double(cap.image.width)))) : cap.image
                _ = try savePNG(outImg, to: sp)
            }
        }

        let bounds = capResult?.logicalBounds ?? scrBounds
        lastBounds = bounds
        let useAX = (mode != "ocr_only")
        let useOCR = (mode != "ax_only")
        let useDet = (mode == "fast" || mode == "accurate" || mode == "dense" || mode == "tiled")
        let accurateOCR = (mode == "accurate" || mode == "dense" || mode == "ocr_only" || activeZoomCell != nil)
        let denseDet = (mode == "dense")
        let isTiled = (mode == "tiled" && activeZoomCell == nil)

        let tPar0 = nowMs()
        let group = DispatchGroup()
        var axList: [UIEntity] = []
        var axCacheHit = false
        var ocrRaw: [(CGRect, String, Float)] = []
        var detRaw: [(CGRect, Float)] = []
        var tileMeta: [[String: Any]] = []
        var dirtyTiles = 0
        var tAX: Double = 0, tOCR: Double = 0, tDet: Double = 0

        if useAX {
            group.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                let t0 = nowMs()
                let res = self.runAX(appQuery: appQuery, bounds: bounds)
                axList = res.entities
                axCacheHit = res.cacheHit
                tAX = nowMs() - t0
                group.leave()
            }
        }
        if isTiled, let cg = capResult?.image {
            group.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                let t0 = nowMs()
                let res = self.runTiledPerception(cg, accurateOCR: true)
                detRaw = res.det
                ocrRaw = res.ocr
                tileMeta = res.tileMeta
                dirtyTiles = res.dirtyCount
                tDet = nowMs() - t0
                tOCR = tDet
                group.leave()
            }
        } else {
            if useOCR, let cg = capResult?.image {
                group.enter()
                DispatchQueue.global(qos: .userInteractive).async {
                    let t0 = nowMs()
                    ocrRaw = self.runVisionOCR(cg, accurate: accurateOCR)
                    tOCR = nowMs() - t0
                    group.leave()
                }
            }
            if useDet, let cg = capResult?.image {
                group.enter()
                DispatchQueue.global(qos: .userInteractive).async {
                    let t0 = nowMs()
                    detRaw = (try? self.runDetector(cg, dense: denseDet)) ?? []
                    tDet = nowMs() - t0
                    group.leave()
                }
            }
        }
        group.wait()
        let tPar = nowMs() - tPar0

        // Spatial IoU Fusion: AX -> OCR -> OmniParser -> SigLIP2 icon classifier
        let tFuse0 = nowMs()
        var fused: [UIEntity] = axList

        // Add OCR text boxes that don't duplicate an AX element's label+box
        for (nr, text, conf) in ocrRaw {
            let sr = CGRect(
                x: bounds.origin.x + nr.origin.x * bounds.width,
                y: bounds.origin.y + nr.origin.y * bounds.height,
                width: nr.width * bounds.width,
                height: nr.height * bounds.height
            )
            if !fused.contains(where: { rectIoU($0.normRect, nr) > 0.45 && !$0.label.isEmpty }) {
                fused.append(UIEntity(
                    ref: "", source: "ocr", role: "Text", label: text, value: "", conf: conf,
                    normRect: nr, screenRect: sr, pid: nil, axPath: nil, actions: [], embedding: nil
                ))
            }
        }

        // Check OmniParser boxes: enrich existing matches or collect unlabeled visual icons
        var unlabeledIconBoxes: [(CGRect, Float)] = []
        for (nr, conf) in detRaw {
            if let idx = fused.firstIndex(where: { rectIoU($0.normRect, nr) > 0.20 }) {
                if fused[idx].source == "ocr" { fused[idx].source = "fused" }
            } else if nr.width < 0.16 && nr.height < 0.16 {
                unlabeledIconBoxes.append((nr, conf))
            }
        }
        // Prioritize icon boxes inside the frontmost window first so active-app buttons are never
        // starved by background windows or dense 4K desktop clutter.
        var frontWinRect: CGRect? = nil
        if let frontPid = NSWorkspace.shared.frontmostApplication?.processIdentifier,
           let wList = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] {
            for w in wList {
                if ((w[kCGWindowOwnerPID as String] as? Int32) ?? 0) == frontPid,
                   let b = w[kCGWindowBounds as String] as? [String: Any],
                   let wx = b["X"] as? Double, let wy = b["Y"] as? Double,
                   let ww = b["Width"] as? Double, let wh = b["Height"] as? Double,
                   ww > 80 && wh > 80 {
                    frontWinRect = CGRect(x: wx, y: wy, width: ww, height: wh)
                    break
                }
            }
        }
        if let fw = frontWinRect {
            unlabeledIconBoxes.sort { a, b in
                let pa = CGPoint(x: bounds.origin.x + a.0.midX * bounds.width, y: bounds.origin.y + a.0.midY * bounds.height)
                let pb = CGPoint(x: bounds.origin.x + b.0.midX * bounds.width, y: bounds.origin.y + b.0.midY * bounds.height)
                let ia = fw.contains(pa), ib = fw.contains(pb)
                if ia != ib { return ia }
                return a.1 > b.1
            }
        }
        let tFuse = nowMs() - tFuse0

        // Classify unlabeled visual icons with cached SigLIP2-Base + negative-class rejection
        let tCls0 = nowMs()
        var cacheHits = 0, cacheMisses = 0, iconsAccepted = 0, iconsRejected = 0
        if classifyIcons, let cg = capResult?.image {
            for (nr, detConf) in unlabeledIconBoxes.prefix(maxIcons) {
                let cropRect = CGRect(
                    x: nr.origin.x * CGFloat(cg.width),
                    y: nr.origin.y * CGFloat(cg.height),
                    width: max(8, nr.width * CGFloat(cg.width)),
                    height: max(8, nr.height * CGFloat(cg.height))
                )
                guard let crop = cg.cropping(to: cropRect),
                      let (cls, hit) = try? classifyIcon(crop)
                else { continue }
                if hit { cacheHits += 1 } else { cacheMisses += 1 }

                let accepted = (!cls.rejected && cls.prob >= minIconProb)
                if !accepted { iconsRejected += 1 }

                if accepted || includeEmbeddings || includeUnlabeled {
                    let sr = CGRect(
                        x: bounds.origin.x + nr.origin.x * bounds.width,
                        y: bounds.origin.y + nr.origin.y * bounds.height,
                        width: nr.width * bounds.width,
                        height: nr.height * bounds.height
                    )
                    if accepted { iconsAccepted += 1 }
                    fused.append(UIEntity(
                        ref: "", source: "icon", role: "IconButton",
                        label: accepted ? cls.label : "unlabeled_widget",
                        value: "", conf: accepted ? cls.prob : detConf * 0.5,
                        normRect: nr, screenRect: sr, pid: nil, axPath: nil, actions: [],
                        embedding: includeEmbeddings ? cls.emb : nil
                    ))
                }
            }
        } else if includeUnlabeled {
            for (nr, detConf) in unlabeledIconBoxes.prefix(maxIcons) {
                let sr = CGRect(
                    x: bounds.origin.x + nr.origin.x * bounds.width,
                    y: bounds.origin.y + nr.origin.y * bounds.height,
                    width: nr.width * bounds.width,
                    height: nr.height * bounds.height
                )
                fused.append(UIEntity(
                    ref: "", source: "icon", role: "IconButton",
                    label: "unlabeled_widget", value: "", conf: detConf,
                    normRect: nr, screenRect: sr, pid: nil, axPath: nil, actions: [], embedding: nil
                ))
            }
        }
        let tCls = nowMs() - tCls0

        // Semantic full-screen state embedding & delta
        let tState0 = nowMs()
        var stateDelta: Double = 1.0
        var stateEmbOut: [Float]? = nil
        if includeStateHash, let cg = capResult?.image {
            if let emb = try? embedSigLIP(cg) {
                if let prev = lastStateEmb {
                    stateDelta = Double(max(0, 1.0 - dotProduct(prev, emb)))
                }
                lastStateEmb = emb
                if includeEmbeddings { stateEmbOut = emb }
            }
        }
        let tState = nowMs() - tState0

        // Assign stable refs (@u1..@uN — persistent per element, never reused),
        // symbolic grid cell + continuous sub-cell (dx, dy), refresh refCache.
        frameSeq += 1
        // Only a full-coverage observe may expire unseen refs: an app/window-
        // scoped, cell-zoomed, or single-pass (ax_only/ocr_only) scan doesn't
        // prove an element outside its coverage actually vanished.
        let fullCoverage = (appQuery ?? "").isEmpty && windowId == nil && (zoomCell ?? "").isEmpty
            && mode != "ax_only" && mode != "ocr_only"
        if fullCoverage {
            refCacheFullFrame = frameSeq
        }
        var curElemRects: [String: CGRect] = [:]
        var elemDicts: [[String: Any]] = []
        elemDicts.reserveCapacity(fused.count)
        let activeCols = activeZoomCell != nil ? effMicro : effCols
        let activeRows = activeZoomCell != nil ? effMicro : effRows

        // Optional fixed 2D ML grid tensor [rows][cols][11]:
        //   [has_ax, has_ocr, has_icon, has_fused, max_conf, count,
        //    top_role_idx, rel_cx, rel_cy, top_label_hash, top_box_area]
        // v2: top_idx (an unstable per-observe element index) was replaced by
        // stable semantics — the top element's role class, a deterministic
        // label hash, and its normalized box area. Old 9-channel episodes
        // zero-pad the two new channels at load time.
        var gridTensor = includeGridTensor
            ? Array(repeating: Array(repeating: [Float](repeating: 0, count: 11), count: activeCols), count: activeRows)
            : []

        for i in 0..<fused.count {
            fused[i].ref = "u\(stableRefId(for: fused[i]))"
            let nmx = min(0.9999, max(0.0, fused[i].normRect.midX))
            let nmy = min(0.9999, max(0.0, fused[i].normRect.midY))
            if let zc = activeZoomCell {
                let fx = nmx * CGFloat(effMicro)
                let fy = nmy * CGFloat(effMicro)
                let sc = min(effMicro - 1, max(0, Int(floor(fx))))
                let sr = min(effMicro - 1, max(0, Int(floor(fy))))
                fused[i].cell = "\(zc).\(sr * effMicro + sc + 1)"
                fused[i].cellDx = Float(min(1.0, max(0.0, fx - CGFloat(sc))))
                fused[i].cellDy = Float(min(1.0, max(0.0, fy - CGFloat(sr))))
            } else {
                let loc = gridCellLocation(normX: nmx, normY: nmy, cols: effCols, rows: effRows)
                fused[i].cell = loc.cell
                fused[i].cellDx = loc.dx
                fused[i].cellDy = loc.dy
            }
            refLock.lock()
            refCache[fused[i].ref] = fused[i]
            refSeenFrame[fused[i].ref] = frameSeq
            curElemRects[fused[i].ref] = fused[i].screenRect
            refLock.unlock()
            elemDicts.append(fused[i].toDict(includeEmbedding: includeEmbeddings))

            if includeGridTensor {
                let gc = min(activeCols - 1, max(0, Int(floor(nmx * CGFloat(activeCols)))))
                let gr = min(activeRows - 1, max(0, Int(floor(nmy * CGFloat(activeRows)))))
                let srcIdx: Int = fused[i].source == "ax" ? 0 : (fused[i].source == "ocr" ? 1 : (fused[i].source == "icon" ? 2 : 3))
                gridTensor[gr][gc][srcIdx] = 1.0
                gridTensor[gr][gc][5] += 1.0
                if fused[i].conf >= gridTensor[gr][gc][4] {
                    gridTensor[gr][gc][4] = fused[i].conf
                    gridTensor[gr][gc][6] = Float(roleClassIndex(fused[i].role)) / 16.0
                    gridTensor[gr][gc][7] = Float(nmx * CGFloat(activeCols) - CGFloat(gc))
                    gridTensor[gr][gc][8] = Float(nmy * CGFloat(activeRows) - CGFloat(gr))
                    gridTensor[gr][gc][9] = Float(labelHashNorm(fused[i].label))
                    gridTensor[gr][gc][10] = Float(min(1.0, fused[i].normRect.width * fused[i].normRect.height))
                }
            }
        }

        // AX coverage is per-app AND only when the scan is unscoped: zoom and
        // window_id crop `bounds`, which filters axList to the crop — treating
        // that as full coverage would expire every off-crop control's refs.
        // Focusing another app still can't falsely expire this app's refs.
        if useAX && (appQuery ?? "").isEmpty && windowId == nil && (zoomCell ?? "").isEmpty {
            refLock.lock()
            for e in axList {
                if let p = e.pid { refCacheAxFrameByPid[p] = frameSeq }
            }
            // A quit app can never be re-covered — expire its refs now or they
            // stay clickable at dead coordinates forever.
            for p in refCacheAxFrameByPid.keys where NSRunningApplication(processIdentifier: p) == nil {
                refCacheAxFrameByPid[p] = frameSeq
            }
            refLock.unlock()
        }

        let tTotal = nowMs() - tAll0
        lastFrameMs = tTotal
        let mouseLoc = NSEvent.mouseLocation
        let mainH = NSScreen.screens.first?.frame.height ?? bounds.height
        let cursorCG = CGPoint(x: mouseLoc.x, y: mainH - mouseLoc.y)
        let front = NSWorkspace.shared.frontmostApplication

        let cellWPt = round((bounds.width / CGFloat(activeCols)) * 10) / 10
        let cellHPt = round((bounds.height / CGFloat(activeRows)) * 10) / 10
        let microWPt = round((lastGridOriginBounds.width / CGFloat(effCols * effMicro)) * 10) / 10
        let microHPt = round((lastGridOriginBounds.height / CGFloat(effRows * effMicro)) * 10) / 10
        var gridInfo: [String: Any] = [
            "cols": activeCols,
            "rows": activeRows,
            "macro_cols": effCols,
            "macro_rows": effRows,
            "micro_sub": effMicro,
            "range": "A1..\(gridColToLetters(effCols - 1))\(effRows)",
            "mode": activeZoomCell != nil ? "micro_\(effMicro)x\(effMicro)" : "macro_\(effCols)x\(effRows)",
            "cell_w_pt": cellWPt,
            "cell_h_pt": cellHPt,
            "micro_w_pt": microWPt,
            "micro_h_pt": microHPt,
        ]
        if let zc = activeZoomCell { gridInfo["zoom_cell"] = zc }
        if !tileMeta.isEmpty {
            gridInfo["tiles"] = tileMeta
            gridInfo["dirty_tiles"] = dirtyTiles
        }

        var resp: [String: Any] = [
            "frame_id": frameSeq,
            "mode": mode,
            "app": front?.localizedName ?? "",
            "bundle_id": front?.bundleIdentifier ?? "",
            "bounds": ["x": Int(bounds.origin.x), "y": Int(bounds.origin.y), "w": Int(bounds.width), "h": Int(bounds.height)],
            "grid": gridInfo,
            "cursor": ["x": Int(round(cursorCG.x)), "y": Int(round(cursorCG.y))],
            "state_delta": round(stateDelta * 10000.0) / 10000.0,
            "count": elemDicts.count,
            "elements": elemDicts,
            "stats": [
                "ax": axList.count,
                "ax_cache_hit": axCacheHit,
                "ocr": ocrRaw.count,
                "detected": detRaw.count,
                "icons_classified": iconsAccepted,
                "icons_rejected": iconsRejected,
                "icon_cache_hits": cacheHits,
                "icon_cache_misses": cacheMisses,
                "dirty_tiles": dirtyTiles,
                "capture_source": capResult?.source ?? "none",
            ],
            "timings_ms": [
                "capture": round(tCap * 10) / 10,
                "ax": round(tAX * 10) / 10,
                "ocr": round(tOCR * 10) / 10,
                "detect": round(tDet * 10) / 10,
                "parallel_wall": round(tPar * 10) / 10,
                "fuse": round(tFuse * 100) / 100,
                "classify": round(tCls * 10) / 10,
                "state_emb": round(tState * 10) / 10,
                "total": round(tTotal * 10) / 10,
            ],
        ]
        // Frame diff: refs added/removed/moved since the last full observe —
        // agents can react to deltas instead of diffing whole scene graphs.
        // Only full-coverage frames diff: a scoped scan would falsely report
        // every off-scope element as removed.
        if fullCoverage {
            refLock.lock()
            var added: [String] = []
            var removed: [String] = []
            var moved: [[String: Any]] = []
            for (ref, r) in curElemRects {
                if let prev = prevElemRects[ref] {
                    if abs(prev.origin.x - r.origin.x) > 4 || abs(prev.origin.y - r.origin.y) > 4 {
                        moved.append(["ref": ref,
                                      "from": [Int(prev.origin.x), Int(prev.origin.y)],
                                      "to": [Int(r.origin.x), Int(r.origin.y)]])
                    }
                } else {
                    added.append(ref)
                }
            }
            for ref in prevElemRects.keys where curElemRects[ref] == nil {
                removed.append(ref)
            }
            prevElemRects = curElemRects
            refLock.unlock()
            resp["diff"] = ["added": added, "removed": removed, "moved": moved]
        }
        if let se = stateEmbOut { resp["state_embedding"] = se }
        if includeGridTensor {
            resp["grid_tensor_shape"] = [activeRows, activeCols, 11]
            resp["grid_tensor"] = gridTensor
        }
        return resp
    }
}

// MARK: - Live Actuation Engine (Mouse, Keyboard, Holds, Bezier Drag, AX, Batch)

let KEY_MAP: [String: CGKeyCode] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36, "enter": 36,
    "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45,
    "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50, "backspace": 51, "delete": 51,
    "escape": 53, "esc": 53, "cmd": 55, "command": 55, "meta": 55, "shift": 56, "capslock": 57,
    "alt": 58, "opt": 58, "option": 58, "ctrl": 59, "control": 59, "fn": 63,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96,
    "f6": 97, "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
    "home": 115, "pageup": 116, "forwarddelete": 117, "end": 119, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
]

let SHIFT_CHAR_MAP: [Character: CGKeyCode] = [
    "!": 18, "@": 19, "#": 20, "$": 21, "%": 23, "^": 22, "&": 26, "*": 28, "(": 25, ")": 29,
    "_": 27, "+": 24, "{": 33, "}": 30, "|": 42, ":": 41, "\"": 39, "<": 43, ">": 47, "?": 44, "~": 50,
]

func parseMods(_ any: Any?) -> CGEventFlags {
    var tokens: [String] = []
    if let s = any as? String {
        tokens = s.lowercased().split(whereSeparator: { $0 == "," || $0 == "+" }).map(String.init)
    } else if let arr = any as? [String] {
        tokens = arr.map { $0.lowercased() }
    }
    var flags: CGEventFlags = []
    for t in tokens {
        switch t.trimmingCharacters(in: .whitespaces) {
        case "cmd", "command", "meta", "super": flags.insert(.maskCommand)
        case "shift": flags.insert(.maskShift)
        case "alt", "opt", "option": flags.insert(.maskAlternate)
        case "ctrl", "control": flags.insert(.maskControl)
        default: break
        }
    }
    return flags
}

func currentCursorCGPoint() -> CGPoint {
    let ev = CGEvent(source: nil)
    return ev?.location ?? .zero
}

// Returns false when the kill switch tripped mid-move so callers abort
// before pressing/dragging — a smooth move is no longer uninterruptible.
func smoothMoveTo(_ target: CGPoint, durationMs: Int, killSwitch: KillSwitchMonitor? = nil) -> Bool {
    let start = currentCursorCGPoint()
    let steps = max(4, min(60, durationMs / 8))
    // Gentle cubic Bezier curve with slight arc for human-like motion
    let dx = target.x - start.x, dy = target.y - start.y
    let cp1 = CGPoint(x: start.x + dx * 0.33 - dy * 0.06, y: start.y + dy * 0.33 + dx * 0.06)
    let cp2 = CGPoint(x: start.x + dx * 0.66 + dy * 0.04, y: start.y + dy * 0.66 - dx * 0.04)
    let sleepUs = UInt32(max(2000, (durationMs * 1000) / steps))
    for i in 1...steps {
        if i % 5 == 0, let ks = killSwitch, ks.isTripped().0 { return false }
        let t = CGFloat(i) / CGFloat(steps)
        let u = 1.0 - t
        let x = u*u*u*start.x + 3*u*u*t*cp1.x + 3*u*t*t*cp2.x + t*t*t*target.x
        let y = u*u*u*start.y + 3*u*u*t*cp1.y + 3*u*t*t*cp2.y + t*t*t*target.y
        let pt = CGPoint(x: x, y: y)
        CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
        // Track each synthetic step so the human-override check compares real
        // mouse moves against the LATEST synthetic position — this is what
        // lets the check run outside batch mode without self-tripping.
        killSwitch?.noteSyntheticPoint(pt)
        usleep(sleepUs)
    }
    return true
}

func resolvePoint(
    _ params: [String: Any],
    engine: ANEFuseEngine,
    refKey: String = "ref",
    cellKey: String = "cell",
    xKey: String = "x",
    yKey: String = "y",
    dxKey: String = "cell_dx",
    dyKey: String = "cell_dy"
) throws -> (CGPoint, UIEntity?) {
    if let rawRef = params[refKey] as? String, !rawRef.isEmpty {
        let clean = rawRef.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "^@", with: "", options: .regularExpression)
        engine.refLock.lock()
        let entOpt = engine.refCache[clean]
        let axWm: Int = (entOpt?.source == "ax" && entOpt?.pid != nil)
            ? (engine.refCacheAxFrameByPid[entOpt!.pid!] ?? 0)
            : engine.refCacheFullFrame
        let entStale = (engine.refSeenFrame[clean] ?? 0) < axWm
        engine.refLock.unlock()
        guard let ent = entOpt else {
            throw NSError(domain: "MacCUA", code: 404, userInfo: [NSLocalizedDescriptionKey: "Ref '@\(clean)' not found — run observe first"])
        }
        if entStale {
            // Ghost guard: the element vanished from the latest full observe
            // (e.g. its dialog closed). Its last-known position may now be a
            // different control, so refuse rather than misclick it.
            throw NSError(domain: "MacCUA", code: 410, userInfo: [NSLocalizedDescriptionKey: "Ref '@\(clean)' target is no longer on screen — re-observe for a fresh ref"])
        }
        return (CGPoint(x: ent.screenRect.midX, y: ent.screenRect.midY), ent)
    }
    if let cellStr = params[cellKey] as? String, !cellStr.isEmpty {
        let (cols, rows, micro) = clampGridDims(
            cols: (params["grid_cols"] as? Int) ?? engine.gridCols,
            rows: (params["grid_rows"] as? Int) ?? engine.gridRows,
            microSub: (params["micro_sub"] as? Int) ?? engine.microSub
        )
        guard let rect = parseGridCellRect(cellStr, within: engine.lastGridOriginBounds, cols: cols, rows: rows, microSub: micro) else {
            let maxCol = gridColToLetters(cols - 1)
            throw NSError(domain: "MacCUA", code: 400, userInfo: [
                NSLocalizedDescriptionKey: "Invalid grid cell '\(cellStr)' (use A1..\(maxCol)\(rows) or .1..\(micro * micro))"
            ])
        }
        let ox = min(1.0, max(0.0, (params[dxKey] as? NSNumber)?.doubleValue ?? 0.5))
        let oy = min(1.0, max(0.0, (params[dyKey] as? NSNumber)?.doubleValue ?? 0.5))
        return (CGPoint(x: rect.origin.x + CGFloat(ox) * rect.width, y: rect.origin.y + CGFloat(oy) * rect.height), nil)
    }
    if let xNum = params[xKey] as? NSNumber, let yNum = params[yKey] as? NSNumber {
        return (CGPoint(x: xNum.doubleValue, y: yNum.doubleValue), nil)
    }
    throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "Provide '\(refKey)', '\(cellKey)' (e.g. 'J5' or 'J5.13'), or '\(xKey)' + '\(yKey)'"])
}

func mouseTypes(for button: String) -> (CGEventType, CGEventType, CGEventType, CGMouseButton) {
    switch button.lowercased() {
    case "right": return (.rightMouseDown, .rightMouseDragged, .rightMouseUp, .right)
    case "middle": return (.otherMouseDown, .otherMouseDragged, .otherMouseUp, .center)
    default: return (.leftMouseDown, .leftMouseDragged, .leftMouseUp, .left)
    }
}

let ACTUATION_METHODS: Set<String> = [
    "focus", "move", "click", "click_and_verify", "mouse_down", "mouse_up", "drag", "scroll",
    "type", "key", "key_down", "key_up", "batch",
]

func performRawClick(pt: CGPoint, ent: UIEntity?, params: [String: Any], engine: ANEFuseEngine, forceCGEvent: Bool = false) -> [String: Any] {
    let button = (params["button"] as? String) ?? "left"
    let clicks = max(1, min(3, (params["clicks"] as? Int) ?? 1))
    let mods = parseMods(params["modifiers"])
    let useAx = forceCGEvent ? false : ((params["use_ax"] as? Bool) ?? true)

    if useAx, let e = ent, button == "left", clicks == 1, mods.isEmpty,
       e.actions.contains("AXPress"), let pid = e.pid, let path = e.axPath,
       let axEl = walkAXPath(pid: pid, pathStr: path) {
        if AXUIElementPerformAction(axEl, "AXPress" as CFString) == .success {
            return ["ok": true, "mode": "ax_press", "ref": e.ref, "label": e.label]
        }
    }
    engine.killSwitch.noteSyntheticPoint(pt)
    if (params["smooth"] as? Bool) == true {
        if !smoothMoveTo(pt, durationMs: (params["duration_ms"] as? Int) ?? 150, killSwitch: engine.killSwitch) {
            return ["ok": false, "error": "kill switch tripped during pointer move", "kill_switch": true]
        }
    } else {
        CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
        usleep(18_000)
    }
    let (downT, _, upT, cgBtn) = mouseTypes(for: button)
    for c in 1...clicks {
        let down = CGEvent(mouseEventSource: nil, mouseType: downT, mouseCursorPosition: pt, mouseButton: cgBtn)
        let up = CGEvent(mouseEventSource: nil, mouseType: upT, mouseCursorPosition: pt, mouseButton: cgBtn)
        down?.flags = mods; up?.flags = mods
        down?.setIntegerValueField(.mouseEventClickState, value: Int64(c))
        up?.setIntegerValueField(.mouseEventClickState, value: Int64(c))
        down?.post(tap: .cghidEventTap)
        usleep(20_000)
        up?.post(tap: .cghidEventTap)
        if c < clicks { usleep(35_000) }
    }
    return ["ok": true, "mode": "cgevent", "x": Int(round(pt.x)), "y": Int(round(pt.y)), "button": button, "clicks": clicks]
}

func captureVerifySnapshot(around pt: CGPoint, engine: ANEFuseEngine) -> (emb: [Float], localPatch: [UInt8])? {
    let cg: CGImage
    let bounds: CGRect
    if let live = engine.screenStream.grabLatest(maxPixelWidth: 1920) {
        cg = live.image; bounds = live.logicalBounds
    } else if let cap = try? captureScreenSCK(displayIndex: engine.screenStream.displayIndex, maxPixelWidth: 1280) {
        cg = cap.image; bounds = cap.logicalBounds
    } else {
        return nil
    }
    guard let emb = try? engine.embedSigLIP(cg) else { return nil }
    // Fast 64x64 local region patch around the target (640x480 logical neighborhood) so tiny changes
    // like a Calculator digit or checkbox toggle are detected reliably on 4K displays!
    let rw = min(bounds.width, 440.0), rh = min(bounds.height, 360.0)
    let rx = min(bounds.maxX - rw, max(bounds.origin.x, pt.x - rw * 0.5))
    let ry = min(bounds.maxY - rh, max(bounds.origin.y, pt.y - rh * 0.5))
    let nx = (rx - bounds.origin.x) / max(1, bounds.width)
    let ny = (ry - bounds.origin.y) / max(1, bounds.height)
    let nw = rw / max(1, bounds.width)
    let nh = rh / max(1, bounds.height)
    let pxRect = CGRect(
        x: nx * CGFloat(cg.width),
        y: ny * CGFloat(cg.height),
        width: max(16, nw * CGFloat(cg.width)),
        height: max(16, nh * CGFloat(cg.height))
    )
    let crop = cg.cropping(to: pxRect) ?? cg
    var patch = [UInt8](repeating: 0, count: 128 * 128 * 4)
    patch.withUnsafeMutableBytes { ptr in
        let ctx = CGContext(
            data: ptr.baseAddress, width: 128, height: 128,
            bitsPerComponent: 8, bytesPerRow: 128 * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        ctx.interpolationQuality = .medium
        ctx.draw(crop, in: CGRect(x: 0, y: 0, width: 128, height: 128))
    }
    return (emb, patch)
}

func patchDiffScore(_ a: [UInt8], _ b: [UInt8]) -> Double {
    guard a.count == b.count, !a.isEmpty else { return 0 }
    var sum: Int = 0
    var changedPixels = 0
    let count = a.count
    var i = 0
    while i + 2 < count {
        let d = abs(Int(a[i]) - Int(b[i])) + abs(Int(a[i + 1]) - Int(b[i + 1])) + abs(Int(a[i + 2]) - Int(b[i + 2]))
        sum += d
        if d > 26 { changedPixels += 1 }
        i += 4
    }
    let pixels = max(1, count / 4)
    let meanDiff = Double(sum) / Double(pixels * 3 * 255)
    // Require >=14 distinct changed pixels to ignore blinking carets / subpixel hover jitter
    let localSignal = changedPixels >= 14 ? min(1.0, Double(changedPixels) / 350.0) : 0.0
    return max(meanDiff, localSignal)
}

func pollStateDelta(baseline: (emb: [Float], localPatch: [UInt8]), baselineAxEvents: Int, around pt: CGPoint, settleMs: Int, expectDelta: Double, engine: ANEFuseEngine) -> (delta: Double, axChanged: Bool, emb: [Float]?) {
    let t0 = nowMs()
    var bestDelta: Double = 0
    var axChanged = false
    var lastEmb: [Float]? = nil
    while true {
        usleep(55_000)
        var done = false
        // A human who grabs the kill switch mid-poll must abort the verify
        // immediately, not after settleMs elapses.
        if engine.killSwitch.isTripped().0 { break }
        autoreleasepool {
            if engine.axTracker.pushEventCount > baselineAxEvents {
                axChanged = true
            }
            if let cur = captureVerifySnapshot(around: pt, engine: engine) {
                lastEmb = cur.emb
                let semDelta = Double(max(0, 1.0 - dotProduct(baseline.emb, cur.emb)))
                let localDelta = patchDiffScore(baseline.localPatch, cur.localPatch)
                let d = max(semDelta, localDelta)
                if d > bestDelta { bestDelta = d }
                if bestDelta >= expectDelta || (axChanged && expectDelta <= 0.1) { done = true }
            }
        }
        if done || (nowMs() - t0) >= Double(settleMs) { break }
    }
    return (bestDelta, axChanged, lastEmb)
}

// Generic post-action verify (#22): type/scroll/key/drag callers that pass
// verify: true get the same proof-of-effect click_and_verify returns —
// semantic+patch delta >= expectDelta, or an AX mutation during the action.
func genericVerify(before: (emb: [Float], localPatch: [UInt8])?, baselineAx: Int, around pt: CGPoint, params: [String: Any], engine: ANEFuseEngine) -> [String: Any] {
    guard let b = before else { return ["verified": false, "verify": "unavailable"] }
    let settleMs = max(60, min(2500, (params["settle_ms"] as? Int) ?? 220))
    let expectDelta = (params["expect_delta"] as? Double) ?? 0.004
    let (d, axc, emb1) = pollStateDelta(baseline: b, baselineAxEvents: baselineAx, around: pt, settleMs: settleMs, expectDelta: expectDelta, engine: engine)
    if let e = emb1 {
        engine.observeLock.lock(); engine.lastStateEmb = e; engine.observeLock.unlock()
    }
    return ["verified": d >= expectDelta || (axc && expectDelta <= 0.1), "delta": round(d * 10000) / 10000, "ax_changed": axc]
}

func verifyAnchor(_ params: [String: Any], engine: ANEFuseEngine) -> CGPoint {
    CGEvent(source: nil)?.location
        ?? CGPoint(x: engine.lastGridOriginBounds.midX, y: engine.lastGridOriginBounds.midY)
}

func handleAction(_ method: String, _ params: [String: Any], engine: ANEFuseEngine) throws -> [String: Any] {
    if ACTUATION_METHODS.contains(method) {
        try engine.killSwitch.checkAllowed()
        engine.killSwitch.noteSyntheticAction()
        engine.axTracker.markDirty()
    }
    switch method {
    case "ping":
        return ["pong": true, "pid": Int(ProcessInfo.processInfo.processIdentifier)]

    case "trigger_kill_switch":
        let reason = (params["reason"] as? String) ?? "manual API trigger"
        engine.killSwitch.trip(reason: reason)
        return engine.killSwitch.status

    case "reset_kill_switch":
        engine.killSwitch.reset()
        return engine.killSwitch.status

    case "status":
        let front = NSWorkspace.shared.frontmostApplication
        let activeIdx = engine.screenStream.displayIndex
        let screens: [[String: Any]] = NSScreen.screens.enumerated().map { idx, s in
            let dispId = (s.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? CGDirectDisplayID) ?? 0
            let cgB = dispId != 0 ? CGDisplayBounds(dispId) : s.frame
            return [
                "index": idx,
                "display_id": Int(dispId),
                "active": idx == activeIdx,
                "x": Int(cgB.origin.x),
                "y": Int(cgB.origin.y),
                "width": Int(cgB.width),
                "height": Int(cgB.height),
                "scale": Double(s.backingScaleFactor),
            ]
        }
        return [
            "ok": true,
            "pid": Int(ProcessInfo.processInfo.processIdentifier),
            "uptime_s": round(Date().timeIntervalSince(engine.startTime) * 10) / 10,
            "accessibility_trusted": AXIsProcessTrusted(),
            "screen_recording_granted": CGPreflightScreenCaptureAccess(),
            "frontmost_app": ["name": front?.localizedName ?? "", "bundle_id": front?.bundleIdentifier ?? "", "pid": Int(front?.processIdentifier ?? 0)],
            "screens": screens,
            "models_loaded": engine.modelsLoadedDescription(),
            "models_missing": engine.modelsMissingDescription(),
            "custom_icons_count": engine.customIcons.count,
            "crop_cache_size": engine.cropCache.count,
            "last_frame_ms": round(engine.lastFrameMs * 10) / 10,
            "scstream": engine.screenStream.stats,
            "ax_observer": engine.axTracker.stats,
            "kill_switch": engine.killSwitch.status,
            "recorder": engine.recorder.status,
            "grid": engine.gridSummary(),
        ]

    case "set_grid":
        _ = engine.applyGridParams(params)
        return engine.gridSummary()

    case "set_display":
        let idx = max(0, (params["display_index"] as? Int) ?? (params["index"] as? Int) ?? 0)
        engine.screenStream.start(displayIndex: idx)
        engine.observeLock.lock()
        engine.tileCache.removeAll()
        engine.lastStateEmb = nil
        engine.observeLock.unlock()
        return ["ok": true, "display_index": idx, "scstream": engine.screenStream.stats]

    case "record_start":
        let task = (params["task"] as? String) ?? "demo"
        let outDir = params["output_dir"] as? String
        let incImg = (params["include_images"] as? Bool) ?? false
        let recSynth = (params["record_synthetic"] as? Bool) ?? false
        var resp = try engine.recorder.start(
            task: task,
            outputDir: outDir,
            includeImages: incImg,
            recordSynthetic: recSynth,
            gridCols: engine.gridCols,
            gridRows: engine.gridRows,
            microSub: engine.microSub,
            bounds: engine.lastGridOriginBounds
        )
        if engine.sigImg == nil {
            resp["embeddings_missing"] = true
            resp["warning"] = "SigLIP2Image.mlmodelc not installed — recorded steps save empty state embeddings (trained policies see zeros); run scripts/setup_models.sh"
        }
        return resp

    case "record_stop":
        return engine.recorder.stop()

    case "record_status":
        return engine.recorder.status

    case "record_list":
        let base = params["output_dir"] as? String
        return ["datasets_dir": (base?.isEmpty == false) ? base! : DEFAULT_DATASETS_DIR, "episodes": engine.recorder.listEpisodes(baseDir: base)]

    case "teach_icon":
        return try engine.teachIcon(params)

    case "list_custom_icons":
        return engine.listCustomIcons()

    case "delete_custom_icon":
        return try engine.deleteCustomIcon(params)

    case "observe":
        return try engine.observe(params)

    case "apps":
        let filter = (params["filter"] as? String)?.lowercased()
        var apps: [[String: Any]] = NSWorkspace.shared.runningApplications
            .filter { $0.activationPolicy == .regular }
            .map { ["name": $0.localizedName ?? "", "bundle_id": $0.bundleIdentifier ?? "", "pid": Int($0.processIdentifier), "active": $0.isActive, "hidden": $0.isHidden] }
        var windows: [[String: Any]] = []
        if let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] {
            for w in list {
                if ((w[kCGWindowLayer as String] as? Int) ?? 0) != 0 { continue }
                let b = (w[kCGWindowBounds as String] as? [String: Any]) ?? [:]
                let bw = (b["Width"] as? Double) ?? 0, bh = (b["Height"] as? Double) ?? 0
                if bw < 20 || bh < 20 { continue }
                windows.append([
                    "window_id": (w[kCGWindowNumber as String] as? Int) ?? 0,
                    "owner": (w[kCGWindowOwnerName as String] as? String) ?? "",
                    "pid": (w[kCGWindowOwnerPID as String] as? Int) ?? 0,
                    "title": (w[kCGWindowName as String] as? String) ?? "",
                    "bounds": ["x": Int(round((b["X"] as? Double) ?? 0)), "y": Int(round((b["Y"] as? Double) ?? 0)), "w": Int(round(bw)), "h": Int(round(bh))],
                ])
            }
        }
        if let f = filter, !f.isEmpty {
            apps = apps.filter { (($0["name"] as? String ?? "").lowercased().contains(f)) || (($0["bundle_id"] as? String ?? "").lowercased().contains(f)) }
            windows = windows.filter { (($0["owner"] as? String ?? "").lowercased().contains(f)) || (($0["title"] as? String ?? "").lowercased().contains(f)) }
        }
        return ["apps": apps, "windows": windows]

    case "focus":
        guard let target = params["app"] as? String, !target.isEmpty else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "focus requires 'app'"])
        }
        try checkAppPolicy(name: target, bundleId: target)
        let allowLaunch = (params["launch"] as? Bool) ?? false
        if let app = findApp(query: target) {
            app.unhide()
            var ok = app.activate(options: [.activateAllWindows])
            Thread.sleep(forTimeInterval: 0.12)
            if !app.isActive {
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
                proc.arguments = (app.bundleIdentifier?.isEmpty == false) ? ["-b", app.bundleIdentifier!] : ["-a", app.localizedName ?? target]
                try? proc.run(); proc.waitUntilExit()
                Thread.sleep(forTimeInterval: 0.2)
                ok = app.isActive || proc.terminationStatus == 0
            }
            return ["focused": ok, "launched": false, "name": app.localizedName ?? target, "bundle_id": app.bundleIdentifier ?? "", "pid": Int(app.processIdentifier)]
        }
        if allowLaunch {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
            proc.arguments = (target.contains(".") && !target.contains(" ")) ? ["-b", target] : ["-a", target]
            try proc.run(); proc.waitUntilExit()
            Thread.sleep(forTimeInterval: 0.5)
            let app = findApp(query: target)
            return ["focused": proc.terminationStatus == 0, "launched": true, "name": app?.localizedName ?? target, "bundle_id": app?.bundleIdentifier ?? "", "pid": Int(app?.processIdentifier ?? 0)]
        }
        throw NSError(domain: "MacCUA", code: 404, userInfo: [NSLocalizedDescriptionKey: "App not running: \(target) (pass launch: true)"])

    case "move":
        _ = try checkFrontmostPolicy()
        let (pt, _) = try resolvePoint(params, engine: engine)
        if (params["smooth"] as? Bool) == true {
            if !smoothMoveTo(pt, durationMs: (params["duration_ms"] as? Int) ?? 180, killSwitch: engine.killSwitch) {
                return ["ok": false, "error": "kill switch tripped during pointer move", "kill_switch": true]
            }
        } else {
            // Mark the destination BEFORE posting: the event tap compares the
            // incoming move to lastSyntheticPt, and an unmarked teleport far
            // from the previous click would look like a human grabbing the
            // mouse (false override trip).
            engine.killSwitch.noteSyntheticPoint(pt)
            CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
        }
        return ["ok": true, "x": Int(round(pt.x)), "y": Int(round(pt.y))]

    case "click":
        _ = try checkFrontmostPolicy()
        let (pt, ent) = try resolvePoint(params, engine: engine)
        return performRawClick(pt: pt, ent: ent, params: params, engine: engine)

    case "click_and_verify":
        _ = try checkFrontmostPolicy()
        let t0 = nowMs()
        let expectDelta = (params["expect_delta"] as? Double) ?? 0.004
        let settleMs = max(60, min(2500, (params["settle_ms"] as? Int) ?? 220))
        let retryMicroZoom = (params["retry_micro_zoom"] as? Bool) ?? true
        let (pt, ent) = try resolvePoint(params, engine: engine)

        guard let beforeSnap = captureVerifySnapshot(around: pt, engine: engine) else {
            let res = performRawClick(pt: pt, ent: ent, params: params, engine: engine)
            return ["ok": true, "verified": false, "attempts": 1, "delta": 0.0, "escalated_micro_zoom": false, "click": res]
        }

        let axBefore = engine.axTracker.pushEventCount
        let attempt1 = performRawClick(pt: pt, ent: ent, params: params, engine: engine)
        let (delta1, ax1, emb1) = pollStateDelta(baseline: beforeSnap, baselineAxEvents: axBefore, around: pt, settleMs: settleMs, expectDelta: expectDelta, engine: engine)
        if let e1 = emb1 {
            engine.observeLock.lock(); engine.lastStateEmb = e1; engine.observeLock.unlock()
        }
        let verified1 = (delta1 >= expectDelta) || (ax1 && expectDelta <= 0.1)
        if verified1 || !retryMicroZoom {
            return [
                "ok": true,
                "verified": verified1,
                "attempts": 1,
                "delta": round(delta1 * 10000) / 10000,
                "ax_changed": ax1,
                "escalated_micro_zoom": false,
                "x": Int(round(pt.x)),
                "y": Int(round(pt.y)),
                "elapsed_ms": round((nowMs() - t0) * 10) / 10,
                "click": attempt1,
            ]
        }

        // Auto-escalate: centered 200x200pt native-4K micro-zoom crop around pt (never slices edge buttons,
        // and never mutates caller's refCache or lastBounds!).
        let dispBounds = engine.screenStream.grabRawBuffer()?.1 ?? NSScreen.screens.first?.frame ?? engine.lastGridOriginBounds
        let nx = min(0.9999, max(0.0, (pt.x - dispBounds.origin.x) / max(1, dispBounds.width)))
        let ny = min(0.9999, max(0.0, (pt.y - dispBounds.origin.y) / max(1, dispBounds.height)))
        let coarseCell = gridCellLocation(normX: nx, normY: ny, cols: engine.gridCols, rows: engine.gridRows).cell

        var refinedPt = pt
        var matchedLabel = ""
        // grabLatest rejects stale frames; with no fresh ring frame fall back to an
        // authoritative one-shot capture or the micro-zoom is silently skipped and
        // attempt2 re-clicks the same missed point.
        if let live4k = engine.screenStream.grabLatest(maxPixelWidth: nil)
            ?? (try? captureScreenSCK(displayIndex: engine.screenStream.displayIndex)) {
            let b = live4k.logicalBounds
            let patchW: CGFloat = min(b.width, 200.0)
            let patchH: CGFloat = min(b.height, 200.0)
            let px0 = min(b.maxX - patchW, max(b.origin.x, pt.x - patchW * 0.5))
            let py0 = min(b.maxY - patchH, max(b.origin.y, pt.y - patchH * 0.5))
            let patchLogical = CGRect(x: px0, y: py0, width: patchW, height: patchH)
            let cropPx = CGRect(
                x: ((px0 - b.origin.x) / max(1, b.width)) * CGFloat(live4k.image.width),
                y: ((py0 - b.origin.y) / max(1, b.height)) * CGFloat(live4k.image.height),
                width: max(16, (patchW / max(1, b.width)) * CGFloat(live4k.image.width)),
                height: max(16, (patchH / max(1, b.height)) * CGFloat(live4k.image.height))
            )
            if let cropImg = live4k.image.cropping(to: cropPx) {
                var cands: [(CGPoint, CGFloat, CGFloat, String)] = []
                if let dets = try? engine.runDetector(cropImg, dense: false, confThresh: 0.04) {
                    for (nr, _) in dets {
                        let cx = patchLogical.origin.x + nr.midX * patchLogical.width
                        let cy = patchLogical.origin.y + nr.midY * patchLogical.height
                        let bw = nr.width * patchLogical.width
                        let bh = nr.height * patchLogical.height
                        cands.append((CGPoint(x: cx, y: cy), bw, bh, "visual_widget"))
                    }
                }
                for (nr, txt, _) in engine.runVisionOCR(cropImg, accurate: false) {
                    let cx = patchLogical.origin.x + nr.midX * patchLogical.width
                    let cy = patchLogical.origin.y + nr.midY * patchLogical.height
                    let bw = nr.width * patchLogical.width
                    let bh = nr.height * patchLogical.height
                    cands.append((CGPoint(x: cx, y: cy), bw, bh, txt))
                }
                var bestDist: Double = 55.0
                for (cpt, bw, bh, lbl) in cands where bw >= 8 && bh >= 8 && bw < 160 && bh < 120 {
                    let d = hypot(Double(cpt.x - pt.x), Double(cpt.y - pt.y))
                    if d < bestDist {
                        bestDist = d
                        refinedPt = cpt
                        matchedLabel = lbl
                    }
                }
            }
        }

        // The kill switch is only checked at RPC entry — re-check before issuing
        // the retry click so a mid-flight trip aborts the second click too.
        let (trippedNow, tripReason) = engine.killSwitch.isTripped()
        if trippedNow {
            return [
                "ok": false,
                "kill_switch": true,
                "error": "Aborted by kill switch: \(tripReason)",
                "verified": verified1,
                "attempts": 1,
                "delta": round(delta1 * 10000) / 10000,
                "ax_changed": ax1,
                "escalated_micro_zoom": false,
                "x": Int(round(pt.x)),
                "y": Int(round(pt.y)),
                "elapsed_ms": round((nowMs() - t0) * 10) / 10,
                "click": attempt1,
            ]
        }
        let attempt2 = performRawClick(pt: refinedPt, ent: nil, params: params, engine: engine, forceCGEvent: true)
        // Poll around the ORIGINAL pt: the verify patch is 440x360pt and refinedPt is
        // always within 55pt, so it still covers the click — while comparing against
        // the same baseline region (a re-centered crop would diff against different
        // pixels and falsely verify).
        let (delta2, ax2, emb2) = pollStateDelta(baseline: beforeSnap, baselineAxEvents: axBefore, around: pt, settleMs: settleMs, expectDelta: expectDelta, engine: engine)
        if let e2 = emb2 {
            engine.observeLock.lock(); engine.lastStateEmb = e2; engine.observeLock.unlock()
        }
        let verified2 = (delta2 >= expectDelta) || (ax2 && expectDelta <= 0.1)
        return [
            "ok": true,
            "verified": verified2,
            "attempts": 2,
            "delta": round(delta2 * 10000) / 10000,
            "delta_attempt1": round(delta1 * 10000) / 10000,
            "ax_changed": ax2,
            "escalated_micro_zoom": true,
            "zoom_cell": coarseCell,
            "refined_point": [Int(round(refinedPt.x)), Int(round(refinedPt.y))],
            "matched_label": matchedLabel,
            "elapsed_ms": round((nowMs() - t0) * 10) / 10,
            "click": attempt2,
        ]

    case "mouse_down":
        _ = try checkFrontmostPolicy()
        let button = (params["button"] as? String) ?? "left"
        let pt: CGPoint = (params["ref"] != nil || params["cell"] != nil || params["x"] != nil) ? (try resolvePoint(params, engine: engine)).0 : currentCursorCGPoint()
        let (downT, _, _, cgBtn) = mouseTypes(for: button)
        CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
        usleep(12_000)
        CGEvent(mouseEventSource: nil, mouseType: downT, mouseCursorPosition: pt, mouseButton: cgBtn)?.post(tap: .cghidEventTap)
        return ["ok": true, "state": "down", "button": button, "x": Int(round(pt.x)), "y": Int(round(pt.y))]

    case "mouse_up":
        _ = try checkFrontmostPolicy()
        let button = (params["button"] as? String) ?? "left"
        let pt: CGPoint = (params["ref"] != nil || params["cell"] != nil || params["x"] != nil) ? (try resolvePoint(params, engine: engine)).0 : currentCursorCGPoint()
        let (_, _, upT, cgBtn) = mouseTypes(for: button)
        CGEvent(mouseEventSource: nil, mouseType: upT, mouseCursorPosition: pt, mouseButton: cgBtn)?.post(tap: .cghidEventTap)
        return ["ok": true, "state": "up", "button": button, "x": Int(round(pt.x)), "y": Int(round(pt.y))]

    case "drag":
        _ = try checkFrontmostPolicy()
        let (p1, _) = try resolvePoint(params, engine: engine, refKey: "from_ref", cellKey: "from_cell", xKey: "x1", yKey: "y1", dxKey: "from_dx", dyKey: "from_dy")
        let (p2, _) = try resolvePoint(params, engine: engine, refKey: "to_ref", cellKey: "to_cell", xKey: "x2", yKey: "y2", dxKey: "to_dx", dyKey: "to_dy")
        let button = (params["button"] as? String) ?? "left"
        let steps = max(4, min(60, (params["steps"] as? Int) ?? 16))
        let durMs = max(40, min(3000, (params["duration_ms"] as? Int) ?? 200))
        let (downT, dragT, upT, cgBtn) = mouseTypes(for: button)

        // Verified drag: baseline the destination BEFORE the drop arrives so
        // the delta isolates the drop itself.
        let verify = (params["verify"] as? Bool) ?? false
        var before: (emb: [Float], localPatch: [UInt8])? = nil
        var axBefore = 0
        if verify {
            before = captureVerifySnapshot(around: p2, engine: engine)
            axBefore = engine.axTracker.pushEventCount
            // The baseline capture takes ~100ms — a kill-switch trip during
            // it must stop the drag BEFORE the first mouse event posts.
            try engine.killSwitch.checkAllowed()
        }
        engine.killSwitch.noteSyntheticPoint(p1)
        CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: p1, mouseButton: .left)?.post(tap: .cghidEventTap)
        usleep(20_000)
        CGEvent(mouseEventSource: nil, mouseType: downT, mouseCursorPosition: p1, mouseButton: cgBtn)?.post(tap: .cghidEventTap)
        usleep(25_000)
        let sleepUs = UInt32((durMs * 1000) / steps)
        let dragEpoch = engine.currentCancelEpoch()
        var lastCur = p1
        for i in 1...steps {
            if i % 5 == 0, engine.killSwitch.isTripped().0 {
                // Release where the pointer actually is — releasing at p2
                // would register a completed drop at the destination.
                CGEvent(mouseEventSource: nil, mouseType: upT, mouseCursorPosition: lastCur, mouseButton: cgBtn)?.post(tap: .cghidEventTap)
                return ["ok": false, "error": "kill switch tripped during drag", "kill_switch": true, "partial": true]
            }
            if i % 5 == 0, engine.cancelledSince(dragEpoch) {
                CGEvent(mouseEventSource: nil, mouseType: upT, mouseCursorPosition: lastCur, mouseButton: cgBtn)?.post(tap: .cghidEventTap)
                return ["ok": false, "cancelled": true, "partial": true]
            }
            let t = CGFloat(i) / CGFloat(steps)
            let cur = CGPoint(x: p1.x + (p2.x - p1.x) * t, y: p1.y + (p2.y - p1.y) * t)
            lastCur = cur
            CGEvent(mouseEventSource: nil, mouseType: dragT, mouseCursorPosition: cur, mouseButton: cgBtn)?.post(tap: .cghidEventTap)
            engine.killSwitch.noteSyntheticPoint(cur)
            usleep(sleepUs)
        }
        CGEvent(mouseEventSource: nil, mouseType: upT, mouseCursorPosition: p2, mouseButton: cgBtn)?.post(tap: .cghidEventTap)
        var resp: [String: Any] = ["ok": true, "from": [Int(p1.x), Int(p1.y)], "to": [Int(p2.x), Int(p2.y)]]
        if verify {
            for (k, v) in genericVerify(before: before, baselineAx: axBefore, around: p2, params: params, engine: engine) { resp[k] = v }
        }
        return resp

    case "scroll":
        _ = try checkFrontmostPolicy()
        let verify = (params["verify"] as? Bool) ?? false
        var anchor = verifyAnchor(params, engine: engine)
        if params["ref"] != nil || params["cell"] != nil || params["x"] != nil {
            let (pt, _) = try resolvePoint(params, engine: engine)
            anchor = pt
            engine.killSwitch.noteSyntheticPoint(pt)
            CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
            usleep(15_000)
        }
        var before: (emb: [Float], localPatch: [UInt8])? = nil
        var axBefore = 0
        if verify {
            before = captureVerifySnapshot(around: anchor, engine: engine)
            axBefore = engine.axTracker.pushEventCount
            try engine.killSwitch.checkAllowed()
        }
        let dx = Int32((params["dx"] as? Int) ?? 0)
        let dy = Int32((params["dy"] as? Int) ?? -5)
        let unit: CGScrollEventUnit = ((params["unit"] as? String) == "pixel") ? .pixel : .line
        CGEvent(scrollWheelEvent2Source: nil, units: unit, wheelCount: 2, wheel1: dy, wheel2: dx, wheel3: 0)?.post(tap: .cghidEventTap)
        var resp: [String: Any] = ["ok": true, "dx": Int(dx), "dy": Int(dy)]
        if verify {
            for (k, v) in genericVerify(before: before, baselineAx: axBefore, around: anchor, params: params, engine: engine) { resp[k] = v }
        }
        return resp

    case "type":
        _ = try checkFrontmostPolicy()
        guard let text = params["text"] as? String else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "type requires 'text'"])
        }
        let useAx = (params["use_ax"] as? Bool) ?? true
        let pressEnter = (params["press_enter"] as? Bool) ?? false
        let verify = (params["verify"] as? Bool) ?? false
        var typeAnchor = verifyAnchor(params, engine: engine)
        var typeBefore: (emb: [Float], localPatch: [UInt8])? = nil
        var typeAxBefore = 0
        if params["ref"] != nil || params["cell"] != nil || params["x"] != nil {
            let (pt, ent) = try resolvePoint(params, engine: engine)
            // Drift guard: a kept ref keys on axPath, so a layout change can
            // rebind it to a different control. If the caller passed the
            // observed box, refuse when the resolved element doesn't overlap
            // it — AX-set on the wrong field silently destroys data.
            if let e = ent, let eb = params["expect_box"] as? [String: Any],
               let ex = (eb["x"] as? NSNumber)?.doubleValue,
               let ey = (eb["y"] as? NSNumber)?.doubleValue,
               let ew = (eb["w"] as? NSNumber)?.doubleValue,
               let eh = (eb["h"] as? NSNumber)?.doubleValue {
                let expectRect = CGRect(x: ex, y: ey, width: ew, height: eh)
                let inter = e.screenRect.intersection(expectRect)
                let interArea = inter.isNull ? CGFloat(0) : inter.width * inter.height
                let union = e.screenRect.width * e.screenRect.height + expectRect.width * expectRect.height - interArea
                if union <= 0 || interArea / union < 0.2 {
                    throw NSError(domain: "MacCUA", code: 409, userInfo: [NSLocalizedDescriptionKey: "Ref '\(e.ref)' resolved to a different element than the observed box — re-observe for a fresh ref"])
                }
            }
            typeAnchor = pt
            if useAx, let e = ent, !pressEnter, let pid = e.pid, let path = e.axPath,
               let axEl = walkAXPath(pid: pid, pathStr: path) {
                _ = AXUIElementSetAttributeValue(axEl, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                if AXUIElementSetAttributeValue(axEl, kAXValueAttribute as CFString, text as CFString) == .success {
                    // .success IS the verification — the AX write landed.
                    return ["ok": true, "mode": "ax_set_value", "chars": text.count, "verified": true]
                }
            }
            engine.killSwitch.noteSyntheticPoint(pt)
            CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
            usleep(15_000)
            CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
            usleep(15_000)
            CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left)?.post(tap: .cghidEventTap)
            usleep(40_000)
        }
        if (params["clear"] as? Bool) == true {
            _ = try handleAction("key", ["combo": "cmd+a"], engine: engine)
            usleep(25_000)
            _ = try handleAction("key", ["combo": "backspace"], engine: engine)
            usleep(25_000)
        }
        // Baseline after focus/clear so the delta isolates the typed text.
        if verify {
            typeBefore = captureVerifySnapshot(around: typeAnchor, engine: engine)
            typeAxBefore = engine.axTracker.pushEventCount
            try engine.killSwitch.checkAllowed()
        }
        let delayMs = max(0, min(80, (params["delay_ms"] as? Int) ?? 6))
        let jitterMs = max(0, min(40, (params["jitter_ms"] as? Int) ?? 0))
        var charsSent = 0
        let typeEpoch = engine.currentCancelEpoch()
        for ch in text {
            charsSent += 1
            // Long types stay interruptible: a human grabbing the kill
            // switch mid-string aborts instead of typing over them.
            if charsSent % 10 == 0, engine.killSwitch.isTripped().0 {
                return ["ok": false, "error": "kill switch tripped during type", "kill_switch": true, "chars_sent": charsSent - 1]
            }
            if charsSent % 10 == 0, engine.cancelledSince(typeEpoch) {
                return ["ok": false, "cancelled": true, "chars_sent": charsSent - 1]
            }
            let lower = String(ch).lowercased()
            var vkey: CGKeyCode = 0
            var flags: CGEventFlags = []
            var useHw = false
            if ch == "\n" { vkey = 36; useHw = true }
            else if ch == "\t" { vkey = 48; useHw = true }
            else if ch == " " { vkey = 49; useHw = true }
            else if let sc = SHIFT_CHAR_MAP[ch] { vkey = sc; flags = .maskShift; useHw = true }
            else if let kc = KEY_MAP[lower], lower.count == 1 { vkey = kc; if ch.isUppercase { flags = .maskShift }; useHw = true }

            if let down = CGEvent(keyboardEventSource: nil, virtualKey: vkey, keyDown: true),
               let up = CGEvent(keyboardEventSource: nil, virtualKey: vkey, keyDown: false) {
                if useHw {
                    down.flags = flags; up.flags = flags
                } else {
                    var u16 = Array(String(ch).utf16)
                    down.keyboardSetUnicodeString(stringLength: u16.count, unicodeString: &u16)
                    up.keyboardSetUnicodeString(stringLength: u16.count, unicodeString: &u16)
                }
                down.post(tap: .cghidEventTap)
                usleep(5_000)
                up.post(tap: .cghidEventTap)
                let extra = jitterMs > 0 ? Int.random(in: 0...jitterMs) : 0
                if delayMs + extra > 0 { usleep(UInt32((delayMs + extra) * 1000)) }
            }
        }
        if pressEnter {
            usleep(25_000)
            _ = try handleAction("key", ["combo": "return"], engine: engine)
        }
        var resp: [String: Any] = ["ok": true, "mode": "cgevent", "chars": text.count, "press_enter": pressEnter]
        if verify {
            for (k, v) in genericVerify(before: typeBefore, baselineAx: typeAxBefore, around: typeAnchor, params: params, engine: engine) { resp[k] = v }
        }
        return resp

    case "key":
        _ = try checkFrontmostPolicy()
        guard let combo = params["combo"] as? String else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "key requires 'combo'"])
        }
        let parts = combo.lowercased().split(separator: "+").map { $0.trimmingCharacters(in: .whitespaces) }
        var flags: CGEventFlags = []
        var keyTok: String? = nil
        for p in parts {
            switch p {
            case "cmd", "command", "meta", "super": flags.insert(.maskCommand)
            case "shift": flags.insert(.maskShift)
            case "alt", "opt", "option": flags.insert(.maskAlternate)
            case "ctrl", "control": flags.insert(.maskControl)
            default: keyTok = p
            }
        }
        guard let kt = keyTok, let code = KEY_MAP[kt] else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "Unknown key in combo '\(combo)'"])
        }
        let verify = (params["verify"] as? Bool) ?? false
        var before: (emb: [Float], localPatch: [UInt8])? = nil
        var axBefore = 0
        var anchor = verifyAnchor(params, engine: engine)
        if verify {
            // A ref/cell target anchors the patch on the control the key is
            // meant for; otherwise the cursor vicinity is the best proxy.
            if params["ref"] != nil || params["cell"] != nil,
               let (pt, _) = try? resolvePoint(params, engine: engine) {
                anchor = pt
            }
            before = captureVerifySnapshot(around: anchor, engine: engine)
            axBefore = engine.axTracker.pushEventCount
            try engine.killSwitch.checkAllowed()
        }
        let down = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true)
        let up = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false)
        down?.flags = flags; up?.flags = flags
        down?.post(tap: .cghidEventTap)
        usleep(20_000)
        up?.post(tap: .cghidEventTap)
        var resp: [String: Any] = ["ok": true, "combo": combo]
        if verify {
            for (k, v) in genericVerify(before: before, baselineAx: axBefore, around: anchor, params: params, engine: engine) { resp[k] = v }
        }
        return resp

    case "key_down", "key_up":
        _ = try checkFrontmostPolicy()
        guard let key = (params["key"] as? String)?.lowercased(), let code = KEY_MAP[key] else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "\(method) requires valid 'key'"])
        }
        let mods = parseMods(params["modifiers"])
        let ev = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: method == "key_down")
        ev?.flags = mods
        ev?.post(tap: .cghidEventTap)
        return ["ok": true, "key": key, "state": method == "key_down" ? "down" : "up"]

    case "clipboard":
        let action = (params["action"] as? String) ?? "get"
        if action == "get" {
            let txt = NSPasteboard.general.string(forType: .string) ?? ""
            return ["text": txt, "chars": txt.count]
        }
        let txt = (params["text"] as? String) ?? ""
        NSPasteboard.general.clearContents()
        let ok = NSPasteboard.general.setString(txt, forType: .string)
        return ["ok": ok, "chars": txt.count]

    case "screenshot":
        if let aq = params["app"] as? String { try checkAppPolicy(name: aq, bundleId: aq) }
        else { _ = try checkFrontmostPolicy() }
        let cap = try captureScreenSCK(appQuery: params["app"] as? String, windowId: params["window_id"] as? Int)
        let outPath = (params["path"] as? String) ?? "/tmp/mac-cua-\(Int(Date().timeIntervalSince1970 * 1000)).png"
        let bytes = try savePNG(cap.image, to: outPath)
        return ["path": outPath, "bytes": bytes, "width": cap.image.width, "height": cap.image.height]

    case "wait_for_change":
        let timeoutMs = Double((params["timeout_ms"] as? Int) ?? 4000)
        let pollMs = min(5000, max(40, (params["poll_ms"] as? Int) ?? 80))
        let minDelta = (params["min_delta"] as? Double) ?? 0.015
        let t0 = nowMs()
        let baseline: [Float]
        engine.observeLock.lock()
        if let prev = engine.lastStateEmb {
            baseline = prev
            engine.observeLock.unlock()
        } else {
            engine.observeLock.unlock()
            let cap = try captureScreenSCK(appQuery: params["app"] as? String, maxPixelWidth: 1280)
            baseline = try engine.embedSigLIP(cap.image)
            engine.observeLock.lock()
            engine.lastStateEmb = baseline
            engine.observeLock.unlock()
        }
        let waitEpoch = engine.currentCancelEpoch()
        while nowMs() - t0 < timeoutMs {
            if engine.cancelledSince(waitEpoch) {
                return ["ok": false, "cancelled": true, "elapsed_ms": round(nowMs() - t0)]
            }
            usleep(UInt32(pollMs * 1000))
            let cap = try captureScreenSCK(appQuery: params["app"] as? String, maxPixelWidth: 1280)
            let emb = try engine.embedSigLIP(cap.image)
            let delta = Double(max(0, 1.0 - dotProduct(baseline, emb)))
            if delta >= minDelta {
                engine.lastStateEmb = emb
                return ["changed": true, "delta": round(delta * 10000) / 10000, "elapsed_ms": round(nowMs() - t0)]
            }
        }
        return ["changed": false, "elapsed_ms": round(nowMs() - t0)]

    case "wait_for":
        // Event-driven wait on a *condition*, not just a pixel delta: polls a
        // fast observe until refs/text/app match. This is the primitive
        // pilots need for "wait until the dialog closes" / "until X appears".
        let timeoutMs = Double((params["timeout_ms"] as? Int) ?? 8000)
        let pollMs = min(5000, max(60, (params["poll_ms"] as? Int) ?? 150))
        let strip = { (s: String) in s.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "^@", with: "", options: .regularExpression) }
        let wantRefGone = (params["ref_gone"] as? String).map(strip)
        let wantRefPresent = (params["ref_present"] as? String).map(strip)
        let wantText = (params["text"] as? String)?.lowercased()
        let wantTextGone = (params["text_gone"] as? String)?.lowercased()
        let wantApp = (params["app"] as? String)?.lowercased()
        guard wantRefGone != nil || wantRefPresent != nil || wantText != nil || wantTextGone != nil || wantApp != nil else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "wait_for requires a condition: ref_gone, ref_present, text, text_gone, or app"])
        }
        let t0 = nowMs()
        // The poll observe is full-screen, so it rewrites the grid's origin
        // bounds — after a window/zoom-scoped observe the caller's next cell
        // click would silently land on the display grid instead. Restore the
        // caller's grid context when the wait returns.
        let savedGridBounds = engine.lastGridOriginBounds
        defer { engine.lastGridOriginBounds = savedGridBounds }
        let waitEpoch = engine.currentCancelEpoch()
        // Push-gated observe (#16): AXObserver events decide when a fresh
        // observe is worth the ~100ms — a dialog closing fires a push event
        // instantly, while an idle screen skips the observe entirely. The
        // fallback cadence keeps OCR text/app conditions (no AX events)
        // responsive at ~2x poll granularity instead of every poll.
        var lastPush = engine.axTracker.pushEventCount
        var lastObsAt = nowMs() - 1e9  // first observe runs immediately
        let fallbackMs = Double(max(pollMs, 300))
        var obs: [String: Any] = [:]
        var obsPending = true
        while true {
            if engine.cancelledSince(waitEpoch) {
                return ["ok": false, "cancelled": true, "elapsed_ms": round(nowMs() - t0)]
            }
            let (tripped, reason) = engine.killSwitch.isTripped()
            if tripped {
                return ["ok": false, "met": false, "error": "kill switch tripped during wait_for: \(reason)", "kill_switch": true]
            }
            let now = nowMs()
            let pushed = engine.axTracker.pushEventCount != lastPush
            if obsPending || pushed || (now - lastObsAt) >= fallbackMs {
                // Icon classification must stay on: icon-only refs are
                // elements too, and skipping it would both blind
                // ref_gone/ref_present to them and leave them un-seen so
                // they go stale mid-wait.
                obs = try engine.observe(["mode": "fast", "classify_icons": true, "include_state_hash": false])
                lastObsAt = nowMs()
                lastPush = engine.axTracker.pushEventCount
                obsPending = false
            } else {
                // Nothing changed since the last observe — nap a slice of the
                // poll interval and re-check push events / the deadline.
                let remainMs = timeoutMs - (now - t0)
                if remainMs <= 0 {
                    return ["ok": true, "met": false, "timeout": true, "elapsed_ms": round(nowMs() - t0)]
                }
                usleep(UInt32(min(50.0, remainMs) * 1000))
                continue
            }
            let elems = (obs["elements"] as? [[String: Any]]) ?? []
            var met = true
            // ref_gone/ref_present mean "would this ref resolve now" — the
            // same staleness rule clicks use. Element-list membership is
            // wrong: the poll covers only the frontmost app's AX tree, so a
            // background app's open dialog would falsely report 'gone'.
            if let want = wantRefGone {
                met = met && !engine.refResolvable(want)
            }
            if let want = wantRefPresent {
                met = met && engine.refResolvable(want)
            }
            if let want = wantText, !want.isEmpty {
                met = met && elems.contains { e in
                    let l = ((e["label"] as? String) ?? "") + " " + ((e["value"] as? String) ?? "")
                    return l.lowercased().contains(want)
                }
            }
            if let want = wantTextGone, !want.isEmpty {
                met = met && !elems.contains { e in
                    let l = ((e["label"] as? String) ?? "") + " " + ((e["value"] as? String) ?? "")
                    return l.lowercased().contains(want)
                }
            }
            if let want = wantApp {
                met = met && ((obs["app"] as? String) ?? "").lowercased().contains(want)
            }
            if met {
                return ["ok": true, "met": true, "elapsed_ms": round(nowMs() - t0)]
            }
            let remainMs = timeoutMs - (nowMs() - t0)
            if remainMs <= 0 {
                return ["ok": true, "met": false, "timeout": true, "elapsed_ms": round(nowMs() - t0), "count": elems.count]
            }
            // Never sleep past the deadline — a late-matching condition must
            // not report met after timeout_ms has elapsed.
            usleep(UInt32(min(Double(pollMs), remainMs) * 1000))
        }

    case "batch":
        guard let actions = params["actions"] as? [[String: Any]] else {
            throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "batch requires 'actions' array"])
        }
        let stopOnErr = (params["stop_on_error"] as? Bool) ?? true
        engine.killSwitch.setBatchRunning(true)
        defer { engine.killSwitch.setBatchRunning(false) }
        let batchEpoch = engine.currentCancelEpoch()
        var results: [[String: Any]] = []
        for (idx, step) in actions.enumerated() {
            if engine.cancelledSince(batchEpoch) {
                results.append(["step": idx, "op": "cancel", "ok": false, "error": "Cancelled by cancel RPC"])
                return ["ok": false, "aborted_at": idx, "cancelled": true, "results": results]
            }
            let (tripped, reason) = engine.killSwitch.isTripped()
            if tripped {
                results.append(["step": idx, "op": "kill_switch", "ok": false, "error": "Aborted by kill switch: \(reason)"])
                return ["ok": false, "aborted_at": idx, "kill_switch": true, "results": results]
            }
            let op = (step["op"] as? String) ?? (step["method"] as? String) ?? ""
            if op == "sleep" {
                let ms = max(0, min(10000, (step["ms"] as? Int) ?? 100))
                usleep(UInt32(ms * 1000))
                results.append(["step": idx, "op": "sleep", "ms": ms, "ok": true])
                continue
            }
            if op == "assert_app" {
                let want = ((step["app"] as? String) ?? "").lowercased()
                let cur = (NSWorkspace.shared.frontmostApplication?.localizedName ?? "").lowercased()
                if !cur.contains(want) {
                    results.append(["step": idx, "op": "assert_app", "ok": false, "expected": want, "actual": cur])
                    if stopOnErr { return ["ok": false, "aborted_at": idx, "results": results] }
                } else {
                    results.append(["step": idx, "op": "assert_app", "ok": true, "actual": cur])
                }
                continue
            }
            do {
                let res = try handleAction(op, step, engine: engine)
                // Handlers report kill-switch aborts and verify failures as
                // ok:false dicts rather than thrown errors — propagate them,
                // or an interrupted type would count as a successful step.
                // 'met': a wait_for that timed out returned ok:true for the
                // RPC contract, but inside a batch an unmet condition is a
                // failed step — stop_on_error must not run what follows it.
                let stepOk = ((res["ok"] as? Bool) ?? true) && ((res["met"] as? Bool) ?? true)
                results.append(["step": idx, "op": op, "ok": stepOk, "result": res])
                if !stepOk && (stopOnErr || (res["kill_switch"] as? Bool) == true) {
                    var abort: [String: Any] = ["ok": false, "aborted_at": idx, "results": results]
                    // Preserve the kill-switch flag so clients can tell a
                    // deliberate abort apart from an ordinary step failure.
                    if (res["kill_switch"] as? Bool) == true { abort["kill_switch"] = true }
                    return abort
                }
            } catch {
                results.append(["step": idx, "op": op, "ok": false, "error": error.localizedDescription])
                if stopOnErr { return ["ok": false, "aborted_at": idx, "results": results] }
            }
        }
        let allOk = !results.contains { ($0["ok"] as? Bool) == false }
        return ["ok": allOk, "completed": results.count, "results": results]

    case "clear_cache":
        // Runs on the actuation lane while observe() iterates these on the
        // perception lane — serialize with observeLock or a mid-iteration
        // removeAll() can crash the daemon.
        engine.observeLock.lock()
        engine.cropCache.removeAll()
        engine.tileCache.removeAll()
        engine.lastStateEmb = nil
        engine.observeLock.unlock()
        return ["ok": true]

    default:
        throw NSError(domain: "MacCUA", code: 404, userInfo: [NSLocalizedDescriptionKey: "Unknown method '\(method)'"])
    }
}

// MARK: - Unix Domain Socket Server

func runSocketServer(socketPath: String, engine: ANEFuseEngine) throws {
    unlink(socketPath)
    let srvFD = socket(AF_UNIX, SOCK_STREAM, 0)
    guard srvFD >= 0 else { fatalError("socket() failed") }

    var addr = sockaddr_un()
    addr.sun_family = sa_family_t(AF_UNIX)
    let pathBytes = Array(socketPath.utf8)
    withUnsafeMutablePointer(to: &addr.sun_path.0) { ptr in
        for i in 0..<min(pathBytes.count, 103) {
            ptr[i] = CChar(bitPattern: pathBytes[i])
        }
        ptr[min(pathBytes.count, 103)] = 0
    }
    let addrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
    let bindRes = withUnsafePointer(to: &addr) { ptr in
        ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(srvFD, $0, addrLen) }
    }
    guard bindRes == 0 else { fatalError("bind(\(socketPath)) failed: errno=\(errno)") }
    chmod(socketPath, 0o600)
    guard listen(srvFD, 32) == 0 else { fatalError("listen() failed") }

    signal(SIGPIPE, SIG_IGN)
    let logLine = "{\"event\":\"ready\",\"pid\":\(ProcessInfo.processInfo.processIdentifier),\"socket\":\"\(socketPath)\"}\n"
    FileHandle.standardOutput.write(Data(logLine.utf8))

    // Two dispatch lanes: perception ops serialize among themselves but run
    // in parallel with actuation, so observes/status no longer queue behind a
    // 2s click_and_verify. Anything not listed is on the actuation lane
    // (conservative default — mutates screen or agent state).
    let lock = NSLock()
    let perceptLock = NSLock()
    let perceptionMethods: Set<String> = [
        "observe", "screenshot", "status", "apps",
        "wait_for", "wait_for_change",
        "record_status", "record_list", "list_custom_icons",
    ]
    var shouldRun = true

    while shouldRun {
        let clientFD = accept(srvFD, nil, nil)
        if clientFD < 0 { continue }

        DispatchQueue.global(qos: .userInteractive).async {
            defer { close(clientFD) }
            let fh = FileHandle(fileDescriptor: clientFD, closeOnDealloc: false)
            var buffer = Data()
            while true {
                let chunk = fh.availableData
                if chunk.isEmpty { break }
                buffer.append(chunk)
                // Reject unbounded requests: a buggy or hostile client
                // shouldn't be able to exhaust daemon memory with a giant line.
                if buffer.count > 1_048_576 {
                    let err: [String: Any] = ["jsonrpc": "2.0", "id": NSNull(),
                                            "error": ["code": -32600, "message": "request exceeds 1MB limit"]]
                    if let out = try? JSONSerialization.data(withJSONObject: err) {
                        fh.write(out + Data([0x0A]))
                    }
                    break
                }
                while let nl = buffer.firstIndex(of: 0x0A) {
                    let lineData = buffer.subdata(in: 0..<nl)
                    buffer.removeSubrange(0...nl)
                    if lineData.isEmpty { continue }

                    autoreleasepool {
                        var respObj: [String: Any] = ["jsonrpc": "2.0"]
                        var reqId: Any = NSNull()
                        do {
                            guard let msg = try JSONSerialization.jsonObject(with: lineData) as? [String: Any],
                                  let method = msg["method"] as? String
                            else {
                                throw NSError(domain: "MacCUA", code: 400, userInfo: [NSLocalizedDescriptionKey: "Invalid JSON-RPC request"])
                            }
                            if let id = msg["id"] { reqId = id }
                            respObj["id"] = reqId
                            let params = (msg["params"] as? [String: Any]) ?? [:]
                            if method == "shutdown" {
                                respObj["result"] = ["shutdown": true]
                                let out = try JSONSerialization.data(withJSONObject: respObj) + Data([0x0A])
                                fh.write(out)
                                lock.lock(); shouldRun = false; lock.unlock()
                                close(srvFD)
                                unlink(socketPath)
                                exit(0)
                            }
                            if method == "cancel" {
                                // Cooperative abort for in-flight long ops
                                // (waits, batches, types, drags). Handled
                                // BEFORE the action lock so it can interleave
                                // while an action on another connection is
                                // still running. Ops capture the epoch at
                                // start, so only work begun before now stops.
                                engine.cancelAllOps()
                                respObj["result"] = ["cancelled": true, "epoch": engine.currentCancelEpoch()]
                            } else if method == "ping" {
                                respObj["result"] = ["pong": true, "pid": Int(ProcessInfo.processInfo.processIdentifier)]
                            } else if method == "trigger_kill_switch" {
                                let reason = (params["reason"] as? String) ?? "manual API trigger"
                                engine.killSwitch.trip(reason: reason)
                                respObj["result"] = engine.killSwitch.status
                            } else if method == "reset_kill_switch" {
                                engine.killSwitch.reset()
                                respObj["result"] = engine.killSwitch.status
                            } else {
                                let lane = perceptionMethods.contains(method) ? perceptLock : lock
                                lane.lock()
                                let result: [String: Any]
                                do {
                                    result = try handleAction(method, params, engine: engine)
                                } catch {
                                    lane.unlock()
                                    throw error
                                }
                                lane.unlock()
                                respObj["result"] = result
                            }
                        } catch {
                            respObj["id"] = reqId
                            respObj["error"] = ["code": -32000, "message": error.localizedDescription]
                        }
                        if let out = try? JSONSerialization.data(withJSONObject: respObj) {
                            fh.write(out + Data([0x0A]))
                        }
                    }
                }
            }
        }
    }
}

// MARK: - Entry Point

let args = CommandLine.arguments
var socketPath = DEFAULT_SOCKET
if let idx = args.firstIndex(of: "--socket"), idx + 1 < args.count {
    socketPath = args[idx + 1]
}

// Acquire exclusive non-blocking flock singleton lock BEFORE loading CoreML models
// so concurrent auto-starts (e.g. Studio + SDK + MCP) never spawn duplicate daemons.
let lockPath = "\(socketPath).lock"
let singletonLockFD = open(lockPath, O_CREAT | O_RDWR, 0o600)
if singletonLockFD < 0 || flock(singletonLockFD, LOCK_EX | LOCK_NB) != 0 {
    FileHandle.standardError.write(Data("mac-cua-daemon: singleton lock already held on \(lockPath); exiting.\n".utf8))
    exit(0)
}
ftruncate(singletonLockFD, 0)
let lockPidStr = "\(ProcessInfo.processInfo.processIdentifier)\n"
_ = lockPidStr.withCString { write(singletonLockFD, $0, strlen($0)) }

do {
    let t0 = nowMs()
    let engine = try ANEFuseEngine(modelsDir: MODELS_DIR)
    let loadMs = nowMs() - t0
    FileHandle.standardError.write(Data("mac-cua-daemon: ready in \(String(format: "%.1f", loadMs)) ms — models: \(engine.modelsLoadedDescription().joined(separator: ", "))\(engine.modelsMissingDescription().isEmpty ? "" : " | missing: \(engine.modelsMissingDescription().joined(separator: ", "))")\n".utf8))
    // Run Unix socket accept loop on a background thread while keeping NSApplication.shared
    // running as a headless background process (.prohibited = no Dock icon) so NSWorkspace,
    // AXObserver push notifications, CGEventTap kill switch/recorder, and SCStream stay 100% live!
    let app = NSApplication.shared
    app.setActivationPolicy(.prohibited)
    DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
        engine.screenStream.start(displayIndex: 0)
        engine.screenStream.startWatchdog()
        engine.axTracker.start()
        engine.killSwitch.start(engine: engine)
    }
    DispatchQueue.global(qos: .userInteractive).async {
        do {
            try runSocketServer(socketPath: socketPath, engine: engine)
        } catch {
            FileHandle.standardError.write(Data("mac-cua-daemon server error: \(error)\n".utf8))
            exit(1)
        }
    }
    app.run()
} catch {
    FileHandle.standardError.write(Data("mac-cua-daemon fatal: \(error)\n".utf8))
    exit(1)
}

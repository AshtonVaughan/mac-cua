import AppKit
import Darwin
import Foundation
import SwiftUI

// ============================================================================
// MacCUA.app — Native macOS 27 Liquid Glass Menu Bar Assistant
//
// Uses authentic macOS 26/27 Liquid Glass (NSGlassEffectView + SwiftUI
// GlassEffectContainer + .glassEffect(.regular.interactive())) talking directly
// to the resident `mac-cua-daemon` over /tmp/mac-cua.sock (0.02ms IPC).
// ============================================================================

let PROJ_DIR: String = {
    if let envDir = ProcessInfo.processInfo.environment["MAC_CUA_DIR"], !envDir.isEmpty {
        return envDir
    }
    let bundleURL = Bundle.main.bundleURL.resolvingSymlinksInPath()
    if bundleURL.pathExtension == "app" {
        return bundleURL.deletingLastPathComponent().deletingLastPathComponent().path
    }
    return URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
        .deletingLastPathComponent().deletingLastPathComponent().path
}()
let SOCKET_PATH = ProcessInfo.processInfo.environment["MAC_CUA_SOCKET"] ?? "/tmp/mac-cua.sock"
let DAEMON_BIN = "\(PROJ_DIR)/bin/mac-cua-daemon"
let VENV_PY = "\(PROJ_DIR)/.venv/bin/python"
let AGENT_SCRIPT = "\(PROJ_DIR)/agent/loop.py"
let ML_RUNNER_SCRIPT = "\(PROJ_DIR)/ml/runner.py"
let UI_SERVER_SCRIPT = "\(PROJ_DIR)/ui/server.py"
let AGENT_STATUS_PATH = "/tmp/mac-cua-agent-status.json"
let ML_RUN_STATUS_PATH = "/tmp/mac-cua-run-status.json"
let MODELS_DIR_PATH = ProcessInfo.processInfo.environment["MAC_CUA_MODELS_DIR"] ?? "\(NSHomeDirectory())/.mac-cua/models"

// MARK: - Zero-Dependency POSIX Unix Socket JSON-RPC 2.0 Client

final class UnixRPCClient: @unchecked Sendable {
    private let socketPath: String
    private var seq: Int = 0
    private let lock = NSLock()

    init(socketPath: String = SOCKET_PATH) {
        self.socketPath = socketPath
    }

    func isDaemonAlive() -> Bool {
        guard FileManager.default.fileExists(atPath: socketPath) else { return false }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var addr = makeSockAddr(socketPath)
        return withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) == 0
            }
        }
    }

    func ensureDaemon() {
        if isDaemonAlive() { return }
        guard FileManager.default.isExecutableFile(atPath: DAEMON_BIN) else { return }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: DAEMON_BIN)
        proc.arguments = ["--socket", socketPath]
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        try? proc.run()
    }

    func call(_ method: String, params: [String: Any] = [:], timeoutSec: Int = 10) throws -> [String: Any] {
        lock.lock()
        seq += 1
        let reqId = seq
        lock.unlock()

        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw NSError(domain: "MacCUA", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to open UNIX socket"])
        }
        defer { close(fd) }

        var tv = timeval(tv_sec: timeoutSec, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

        var addr = makeSockAddr(socketPath)
        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard rc == 0 else {
            throw NSError(domain: "MacCUA", code: 2, userInfo: [NSLocalizedDescriptionKey: "Daemon offline"])
        }

        let reqObj: [String: Any] = ["jsonrpc": "2.0", "id": reqId, "method": method, "params": params]
        var payload = try JSONSerialization.data(withJSONObject: reqObj)
        payload.append(0x0A)
        _ = payload.withUnsafeBytes { ptr in
            send(fd, ptr.baseAddress, payload.count, 0)
        }

        var responseData = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        while true {
            let n = recv(fd, &chunk, chunk.count, 0)
            if n <= 0 { break }
            responseData.append(contentsOf: chunk[0..<n])
            if responseData.contains(0x0A) { break }
        }
        guard let nl = responseData.firstIndex(of: 0x0A) else {
            throw NSError(domain: "MacCUA", code: 3, userInfo: [NSLocalizedDescriptionKey: "Empty RPC response"])
        }
        let line = responseData.subdata(in: 0..<nl)
        guard let obj = try JSONSerialization.jsonObject(with: line) as? [String: Any] else {
            throw NSError(domain: "MacCUA", code: 4, userInfo: [NSLocalizedDescriptionKey: "Invalid JSON-RPC response"])
        }
        if let err = obj["error"] as? [String: Any], let msg = err["message"] as? String {
            throw NSError(domain: "MacCUA", code: 5, userInfo: [NSLocalizedDescriptionKey: msg])
        }
        return (obj["result"] as? [String: Any]) ?? [:]
    }

    private func makeSockAddr(_ path: String) -> sockaddr_un {
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        withUnsafeMutablePointer(to: &addr.sun_path.0) { ptr in
            for i in 0..<min(bytes.count, 103) {
                ptr[i] = CChar(bitPattern: bytes[i])
            }
            ptr[min(bytes.count, 103)] = 0
        }
        return addr
    }
}

// MARK: - View Models

struct DetectedElementItem: Identifiable, Hashable {
    let id: String
    let ref: String
    let source: String
    let role: String
    let label: String
    let cell: String
    let conf: Double
}

struct TrainedModelItem: Identifiable, Hashable {
    let id: String
    let name: String
    let grid: String
    let inferMs: Double?
}

enum AssistantTab: String, CaseIterable, Identifiable {
    case assist = "Assist"
    case vision = "Vision"
    case mlx = "MLX"
    var id: String { rawValue }
    var icon: String {
        switch self {
        case .assist: return "sparkles"
        case .vision: return "eye"
        case .mlx: return "cpu"
        }
    }
}

struct CloudProviderOption: Identifiable, Hashable {
    let id: String
    let name: String
    let defaultModel: String
    let envKey: String?
}

let CLOUD_PROVIDERS: [CloudProviderOption] = [
    CloudProviderOption(id: "deepseek", name: "DeepSeek", defaultModel: "deepseek-flash", envKey: "DEEPSEEK_API_KEY"),
    CloudProviderOption(id: "gemini", name: "Gemini", defaultModel: "gemini-2.5-flash", envKey: "GEMINI_API_KEY"),
    CloudProviderOption(id: "anthropic", name: "Claude", defaultModel: "claude-sonnet-4-5", envKey: "ANTHROPIC_API_KEY"),
    CloudProviderOption(id: "openrouter", name: "OpenRouter", defaultModel: "google/gemini-2.5-flash", envKey: "OPENROUTER_API_KEY"),
    CloudProviderOption(id: "openai", name: "OpenAI", defaultModel: "gpt-4.1-mini", envKey: "OPENAI_API_KEY"),
    CloudProviderOption(id: "ollama", name: "Ollama", defaultModel: "qwen2.5-vl:7b", envKey: nil),
]

@MainActor
final class AssistantStore: ObservableObject {
    let rpc = UnixRPCClient()

    // Live daemon telemetry
    @Published var connected: Bool = false
    @Published var daemonPid: Int = 0
    @Published var scstreamActive: Bool = false
    @Published var axTrusted: Bool = false
    @Published var srGranted: Bool = false
    @Published var frontApp: String = "macOS"
    @Published var lastFrameMs: Double = 0
    @Published var gridRange: String = "A1..X14"
    @Published var gridPresetIdx: Int = 0 // 0=24x14x5, 1=32x18x4, 2=16x9x4
    @Published var gridSpecText: String = "16pt"
    @Published var customIconsCount: Int = 0

    // Kill switch & Shadow Recorder
    @Published var killTripped: Bool = false
    @Published var killReason: String = ""
    @Published var isRecording: Bool = false
    @Published var recordedSteps: Int = 0
    @Published var recTaskName: String = "custom_task"
    @Published var episodeCount: Int = 0

    // UI state
    @Published var selectedTab: AssistantTab = .assist
    @Published var isPinned: Bool = false
    @Published var statusLine: String = "Ready on Apple Silicon ANE"

    // Cloud Agent state
    @Published var goalText: String = ""
    @Published var providerId: String = "deepseek"
    @Published var modelName: String = "deepseek-flash"
    @Published var apiKeyOverride: String = ""
    @Published var showApiKeyField: Bool = false
    @Published var attachVision: Bool = false
    @Published var agentRunning: Bool = false
    @Published var agentStepText: String = ""
    @Published var agentTraceLines: [String] = []
    private var agentProc: Process?

    // Vision quick inspector
    @Published var observing: Bool = false
    @Published var elements: [DetectedElementItem] = []
    @Published var cellInput: String = ""
    @Published var teachLabelInput: String = ""

    // MLX policy runner
    @Published var trainedModels: [TrainedModelItem] = []
    @Published var selectedModel: String = ""
    @Published var mlxLiveClicks: Bool = false
    @Published var mlxRunning: Bool = false
    @Published var mlxTraceLines: [String] = []
    private var mlxProc: Process?

    var onMenuBadgeChange: (() -> Void)?
    private var pollTimer: Timer?

    let gridPresets: [(id: String, short: String, microPt: String)] = [
        ("24x14x5", "24×14", "16pt"),
        ("32x18x4", "32×18", "15pt"),
        ("16x9x4", "16×9", "30pt"),
    ]

    init() {
        // Default to official DeepSeek V4.1 Flash if ~/.mac-cua/.env or env has DEEPSEEK_API_KEY
        let env = ProcessInfo.processInfo.environment
        let envFile = (try? String(contentsOfFile: "\(NSHomeDirectory())/.mac-cua/.env", encoding: .utf8)) ?? ""
        if env["DEEPSEEK_API_KEY"] != nil || envFile.contains("DEEPSEEK_API_KEY=") {
            providerId = "deepseek"; modelName = "deepseek-flash"
        } else if env["GEMINI_API_KEY"] != nil || env["GOOGLE_API_KEY"] != nil {
            providerId = "gemini"; modelName = "gemini-2.5-flash"
        } else if env["ANTHROPIC_API_KEY"] != nil {
            providerId = "anthropic"; modelName = "claude-sonnet-4-5"
        } else if env["OPENROUTER_API_KEY"] != nil {
            providerId = "openrouter"; modelName = "google/gemini-2.5-flash"
        } else if env["OPENAI_API_KEY"] != nil {
            providerId = "openai"; modelName = "gpt-4.1-mini"
        }
        refreshModels()
        startPolling()
    }

    func startPolling() {
        pollTimer?.invalidate()
        refreshStatus()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 1.5, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.refreshStatus()
                self?.pollBackgroundProcesses()
            }
        }
    }

    func refreshStatus() {
        let client = rpc
        DispatchQueue.global(qos: .utility).async {
            if !client.isDaemonAlive() {
                client.ensureDaemon()
            }
            let st = try? client.call("status", timeoutSec: 3)
            let eps = (try? client.call("record_list", timeoutSec: 3))?["episodes"] as? [[String: Any]]
            Task { @MainActor in
                guard let st = st, (st["ok"] as? Bool) == true else {
                    self.connected = false
                    self.statusLine = "Starting mac-cua-daemon…"
                    self.onMenuBadgeChange?()
                    return
                }
                self.connected = true
                self.daemonPid = (st["pid"] as? Int) ?? 0
                self.axTrusted = (st["accessibility_trusted"] as? Bool) ?? false
                self.srGranted = (st["screen_recording_granted"] as? Bool) ?? false
                self.lastFrameMs = (st["last_frame_ms"] as? Double) ?? 0
                self.customIconsCount = (st["custom_icons_count"] as? Int) ?? 0
                if let fa = st["frontmost_app"] as? [String: Any], let name = fa["name"] as? String, !name.isEmpty {
                    self.frontApp = name
                }
                if let sc = st["scstream"] as? [String: Any] {
                    self.scstreamActive = (sc["active"] as? Bool) ?? false
                }
                if let g = st["grid"] as? [String: Any] {
                    self.gridRange = (g["range"] as? String) ?? "A1..X14"
                    let cols = (g["cols"] as? Int) ?? 24
                    self.gridPresetIdx = cols == 32 ? 1 : (cols == 16 ? 2 : 0)
                    if let mw = g["micro_w_pt"] as? Double {
                        self.gridSpecText = "\(Int(round(mw)))pt"
                    }
                }
                if let ks = st["kill_switch"] as? [String: Any] {
                    self.killTripped = (ks["tripped"] as? Bool) ?? false
                    self.killReason = (ks["reason"] as? String) ?? ""
                }
                if let rec = st["recorder"] as? [String: Any] {
                    self.isRecording = (rec["recording"] as? Bool) ?? false
                    self.recordedSteps = (rec["steps_recorded"] as? Int) ?? 0
                }
                if let eps = eps {
                    self.episodeCount = eps.count
                }
                self.onMenuBadgeChange?()
            }
        }
    }

    func observeNow() {
        guard !observing else { return }
        observing = true
        statusLine = "Observing 4K screen…"
        let client = rpc
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let res = try client.call("observe", params: ["mode": "fast", "classify_icons": true], timeoutSec: 10)
                let tm = (res["timings_ms"] as? [String: Any])?["total"] as? Double ?? 0
                let rawEls = (res["elements"] as? [[String: Any]]) ?? []
                let items: [DetectedElementItem] = rawEls.prefix(40).map { e in
                    let ref = (e["ref"] as? String) ?? ""
                    return DetectedElementItem(
                        id: ref,
                        ref: ref,
                        source: (e["source"] as? String) ?? "ocr",
                        role: (e["role"] as? String) ?? "",
                        label: (e["label"] as? String) ?? "",
                        cell: (e["cell"] as? String) ?? "",
                        conf: (e["conf"] as? Double) ?? 0
                    )
                }
                Task { @MainActor in
                    self.observing = false
                    self.lastFrameMs = tm
                    self.elements = items
                    self.statusLine = "Observed \(rawEls.count) elements in \(String(format: "%.1f", tm)) ms"
                }
            } catch {
                Task { @MainActor in
                    self.observing = false
                    self.statusLine = "Observe failed: \(error.localizedDescription)"
                }
            }
        }
    }

    func toggleKillSwitch() {
        let shouldReset = killTripped
        let client = rpc
        DispatchQueue.global(qos: .userInitiated).async {
            _ = try? client.call(
                shouldReset ? "reset_kill_switch" : "trigger_kill_switch",
                params: shouldReset ? [:] : ["reason": "Liquid Glass Menu Bar"]
            )
            Task { @MainActor in
                self.killTripped = !shouldReset
                self.statusLine = shouldReset ? "Kill Switch reset — ARMED" : "KILL SWITCH TRIPPED — Actuation locked"
                if !shouldReset {
                    self.stopAgent()
                    self.stopMLX()
                }
                self.onMenuBadgeChange?()
            }
        }
    }

    func toggleRecording() {
        let stopNow = isRecording
        let taskSlug = recTaskName.trimmingCharacters(in: .whitespacesAndNewlines)
        let client = rpc
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                if stopNow {
                    let res = try client.call("record_stop")
                    let steps = (res["steps"] as? Int) ?? 0
                    Task { @MainActor in
                        self.isRecording = false
                        self.statusLine = "Saved episode (\(steps) steps)"
                        self.refreshStatus()
                    }
                } else {
                    _ = try client.call("record_start", params: ["task": taskSlug.isEmpty ? "demo" : taskSlug])
                    Task { @MainActor in
                        self.isRecording = true
                        self.recordedSteps = 0
                        self.statusLine = "Recording live clicks & keys…"
                        self.onMenuBadgeChange?()
                    }
                }
            } catch {
                Task { @MainActor in
                    self.statusLine = "Recorder error: \(error.localizedDescription)"
                }
            }
        }
    }

    func cycleGridPreset() {
        let nextIdx = (gridPresetIdx + 1) % gridPresets.count
        let preset = gridPresets[nextIdx]
        let client = rpc
        DispatchQueue.global(qos: .userInitiated).async {
            if let res = try? client.call("set_grid", params: ["preset": preset.id]) {
                let range = (res["range"] as? String) ?? "A1..X14"
                Task { @MainActor in
                    self.gridPresetIdx = nextIdx
                    self.gridRange = range
                    self.gridSpecText = preset.microPt
                    self.statusLine = "Grid set to \(preset.short) (\(range) · \(preset.microPt) micro)"
                }
            }
        }
    }

    func clickElement(ref: String) {
        statusLine = "Clicking & verifying @\(ref)…"
        let client = rpc
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let res = try client.call("click_and_verify", params: ["ref": ref])
                let ver = (res["verified"] as? Bool) ?? false
                let att = (res["attempts"] as? Int) ?? 1
                Task { @MainActor in
                    self.statusLine = "@\(ref) clicked (verified=\(ver), attempts=\(att))"
                }
            } catch {
                Task { @MainActor in
                    self.statusLine = "Click error: \(error.localizedDescription)"
                }
            }
        }
    }

    func clickOrZoomCell(zoom: Bool) {
        let c = cellInput.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        guard !c.isEmpty else { return }
        let client = rpc
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                if zoom {
                    let res = try client.call("observe", params: ["mode": "fast", "cell": c.split(separator: ".").first.map(String.init) ?? c])
                    let cnt = (res["count"] as? Int) ?? 0
                    Task { @MainActor in
                        self.statusLine = "Zoomed \(c): \(cnt) micro elements"
                    }
                } else {
                    let res = try client.call("click_and_verify", params: ["cell": c])
                    let ver = (res["verified"] as? Bool) ?? false
                    Task { @MainActor in
                        self.statusLine = "Clicked cell \(c) (verified=\(ver))"
                    }
                }
            } catch {
                Task { @MainActor in
                    self.statusLine = "Cell error: \(error.localizedDescription)"
                }
            }
        }
    }

    func teachCellIcon() {
        let lbl = teachLabelInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let tgt = cellInput.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        guard !lbl.isEmpty, !tgt.isEmpty else {
            statusLine = "Enter both cell/@ref and icon label"
            return
        }
        let client = rpc
        let isRef = tgt.hasPrefix("@") || tgt.hasPrefix("U")
        var params: [String: Any] = ["label": lbl]
        if isRef { params["ref"] = tgt.lowercased() } else { params["cell"] = tgt }
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let res = try client.call("teach_icon", params: params)
                let ms = (res["elapsed_ms"] as? Double) ?? 0
                Task { @MainActor in
                    self.teachLabelInput = ""
                    self.statusLine = "Taught '\(lbl)' in \(String(format: "%.1f", ms)) ms"
                    self.refreshStatus()
                }
            } catch {
                Task { @MainActor in
                    self.statusLine = "Teach error: \(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - Cloud Agent Runner

    func hasConfiguredKey(for provId: String) -> Bool {
        if !apiKeyOverride.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return true }
        guard let envKey = CLOUD_PROVIDERS.first(where: { $0.id == provId })?.envKey else { return true }
        if ProcessInfo.processInfo.environment[envKey] != nil { return true }
        let envFile = (try? String(contentsOfFile: "\(NSHomeDirectory())/.mac-cua/.env", encoding: .utf8)) ?? ""
        return envFile.contains("\(envKey)=")
    }

    func selectProvider(_ id: String) {
        providerId = id
        if let p = CLOUD_PROVIDERS.first(where: { $0.id == id }) {
            modelName = p.defaultModel
        }
    }

    func runAgentGoal() {
        let goal = goalText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !goal.isEmpty, !agentRunning else { return }
        if killTripped {
            statusLine = "Reset Kill Switch before running agent"
            return
        }
        agentRunning = true
        agentStepText = "Starting \(providerId)…"
        agentTraceLines = ["Goal: \(goal)"]
        statusLine = "Agent running (\(modelName))…"
        onMenuBadgeChange?()

        try? "{\"running\":true,\"trace\":[]}".write(toFile: AGENT_STATUS_PATH, atomically: true, encoding: .utf8)

        let proc = Process()
        let py: String
        if FileManager.default.isExecutableFile(atPath: VENV_PY) {
            py = VENV_PY
        } else if FileManager.default.isExecutableFile(atPath: "/opt/homebrew/bin/python3") {
            py = "/opt/homebrew/bin/python3"
        } else {
            py = "/usr/bin/python3"
        }
        proc.executableURL = URL(fileURLWithPath: py)
        var args = [
            AGENT_SCRIPT, goal,
            "--provider", providerId,
            "--model", modelName.isEmpty ? "deepseek-flash" : modelName,
            "--mode", "fast",
            "--max-steps", "12",
            "--status-file", AGENT_STATUS_PATH,
        ]
        if attachVision { args.append("--vision") }
        proc.arguments = args

        var env = ProcessInfo.processInfo.environment
        let keyTrim = apiKeyOverride.trimmingCharacters(in: .whitespacesAndNewlines)
        if !keyTrim.isEmpty, let envKey = CLOUD_PROVIDERS.first(where: { $0.id == providerId })?.envKey {
            env[envKey] = keyTrim
        }
        proc.environment = env
        proc.standardOutput = FileHandle.nullDevice
        let errPipe = Pipe()
        proc.standardError = errPipe
        proc.terminationHandler = { [weak self] p in
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            let errStr = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            Task { @MainActor in
                guard let self = self else { return }
                self.pollBackgroundProcesses()
                self.agentRunning = false
                if p.terminationStatus != 0 && !errStr.isEmpty {
                    self.agentTraceLines.append("Error: \(String(errStr.prefix(160)))")
                    self.statusLine = "Agent stopped with error"
                } else if self.agentStepText.isEmpty || self.agentStepText.hasPrefix("Starting") {
                    self.statusLine = "Agent completed"
                }
                self.onMenuBadgeChange?()
            }
        }
        do {
            try proc.run()
            agentProc = proc
        } catch {
            agentRunning = false
            statusLine = "Failed to launch agent: \(error.localizedDescription)"
        }
    }

    func stopAgent() {
        if let p = agentProc, p.isRunning { p.terminate() }
        agentProc = nil
        agentRunning = false
        agentStepText = "Stopped"
        onMenuBadgeChange?()
    }

    // MARK: - MLX Models & Policy Runner

    func refreshModels() {
        var found: [TrainedModelItem] = []
        let fm = FileManager.default
        if let names = try? fm.contentsOfDirectory(atPath: MODELS_DIR_PATH) {
            for name in names.sorted(by: >) {
                let cfgPath = "\(MODELS_DIR_PATH)/\(name)/config.json"
                guard let data = try? Data(contentsOf: URL(fileURLWithPath: cfgPath)),
                      let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
                else { continue }
                let cols = (cfg["grid_cols"] as? Int) ?? 24
                let rows = (cfg["grid_rows"] as? Int) ?? 14
                var inferMs: Double? = nil
                let metPath = "\(MODELS_DIR_PATH)/\(name)/metrics.json"
                if let md = try? Data(contentsOf: URL(fileURLWithPath: metPath)),
                   let mo = try? JSONSerialization.jsonObject(with: md) as? [String: Any] {
                    inferMs = mo["infer_p50_ms"] as? Double
                }
                found.append(TrainedModelItem(id: name, name: name, grid: "\(cols)×\(rows)", inferMs: inferMs))
            }
        }
        trainedModels = found
        if selectedModel.isEmpty || !found.contains(where: { $0.name == selectedModel }) {
            selectedModel = found.first?.name ?? ""
        }
    }

    func runMLXPolicy() {
        guard !selectedModel.isEmpty, !mlxRunning else { return }
        mlxRunning = true
        mlxTraceLines = ["Running \(selectedModel) (\(mlxLiveClicks ? "LIVE" : "Dry Run"))…"]
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: FileManager.default.isExecutableFile(atPath: VENV_PY) ? VENV_PY : "/usr/bin/python3")
        var args = [
            ML_RUNNER_SCRIPT,
            "--model", selectedModel,
            "--max-steps", "12",
            "--fps", "10",
            "--status-file", ML_RUN_STATUS_PATH,
        ]
        if mlxLiveClicks { args.append("--live") }
        proc.arguments = args
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        proc.terminationHandler = { [weak self] _ in
            Task { @MainActor in
                self?.pollBackgroundProcesses()
                self?.mlxRunning = false
            }
        }
        do {
            try proc.run()
            mlxProc = proc
        } catch {
            mlxRunning = false
            statusLine = "MLX runner error: \(error.localizedDescription)"
        }
    }

    func stopMLX() {
        if let p = mlxProc, p.isRunning { p.terminate() }
        mlxProc = nil
        mlxRunning = false
    }

    func openStudio() {
        // Auto-start ui/server.py if port 7788 isn't listening, then open in browser
        DispatchQueue.global(qos: .userInitiated).async {
            var listening = false
            let fd = socket(AF_INET, SOCK_STREAM, 0)
            if fd >= 0 {
                var sin = sockaddr_in()
                sin.sin_family = sa_family_t(AF_INET)
                sin.sin_port = in_port_t(7788).bigEndian
                inet_pton(AF_INET, "127.0.0.1", &sin.sin_addr)
                listening = withUnsafePointer(to: &sin) {
                    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                        connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
                    }
                }
                close(fd)
            }
            if !listening {
                let p = Process()
                let py: String
                if FileManager.default.isExecutableFile(atPath: VENV_PY) {
                    py = VENV_PY
                } else if FileManager.default.isExecutableFile(atPath: "/opt/homebrew/bin/python3") {
                    py = "/opt/homebrew/bin/python3"
                } else {
                    py = "/usr/bin/python3"
                }
                p.executableURL = URL(fileURLWithPath: py)
                p.arguments = [UI_SERVER_SCRIPT]
                p.standardOutput = FileHandle.nullDevice
                p.standardError = FileHandle.nullDevice
                try? p.run()
                usleep(900_000)
            }
            DispatchQueue.main.async {
                NSWorkspace.shared.open(URL(string: "http://127.0.0.1:7788/")!)
            }
        }
    }

    private func pollBackgroundProcesses() {
        if let data = try? Data(contentsOf: URL(fileURLWithPath: AGENT_STATUS_PATH)),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            let steps = (obj["steps_completed"] as? Int) ?? 0
            let maxS = (obj["max_steps"] as? Int) ?? 12
            let err = (obj["error"] as? String) ?? ""
            let summary = (obj["summary"] as? String) ?? ""
            let stopR = (obj["stop_reason"] as? String) ?? ""
            if agentRunning {
                agentStepText = "Step \(steps)/\(maxS)"
            } else if !stopR.isEmpty {
                agentStepText = stopR.uppercased()
            }
            if let tr = obj["trace"] as? [[String: Any]], !tr.isEmpty {
                var lines = tr.suffix(5).map { t -> String in
                    let st = (t["step"] as? Int) ?? 0
                    let act = (t["action"] as? [String: Any]) ?? [:]
                    let name = (act["action"] as? String) ?? "?"
                    let arg = (act["app"] as? String) ?? (act["ref"] as? String) ?? (act["cell"] as? String) ?? (act["text"] as? String) ?? (act["combo"] as? String) ?? ""
                    let obsMs = (t["obs_ms"] as? Double) ?? 0
                    return "#\(st) \(name)(\(arg.prefix(18))) · \(Int(obsMs))ms"
                }
                if !summary.isEmpty { lines.append("✓ \(summary)") }
                if !err.isEmpty { lines.append("✕ \(err.prefix(110))") }
                agentTraceLines = lines
            } else if !err.isEmpty {
                agentTraceLines = ["✕ \(err.prefix(140))"]
            }
        }
        if let data = try? Data(contentsOf: URL(fileURLWithPath: ML_RUN_STATUS_PATH)),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let tr = obj["trace"] as? [[String: Any]], !tr.isEmpty {
            mlxTraceLines = tr.suffix(5).map { t in
                let st = (t["step"] as? Int) ?? 0
                let typ = (t["type"] as? String) ?? "click"
                let cell = (t["cell"] as? String) ?? ""
                let obsMs = (t["obs_ms"] as? Double) ?? 0
                let mlxMs = (t["mlx_infer_ms"] as? Double) ?? 0
                return "#\(st) \(typ) \(cell) · \(Int(obsMs))+\(String(format: "%.1f", mlxMs))ms"
            }
        }
    }
}

// MARK: - Liquid Glass SwiftUI Assistant View

@available(macOS 26.0, *)
struct LiquidGlassAssistantView: View {
    @ObservedObject var store: AssistantStore
    var onClose: () -> Void
    var onHeightChange: (CGFloat) -> Void

    var body: some View {
        GlassEffectContainer(spacing: 12) {
            VStack(spacing: 12) {
                headerBar
                tabBar
                Group {
                    switch store.selectedTab {
                    case .assist: assistSection
                    case .vision: visionSection
                    case .mlx: mlxSection
                    }
                }
                footerBar
            }
            .padding(14)
        }
        .frame(width: 392)
        .fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGFloat.self) { proxy in
            proxy.size.height
        } action: { newHeight in
            onHeightChange(newHeight)
        }
    }

    // MARK: Top Header
    private var headerBar: some View {
        HStack(spacing: 8) {
            // Live orb + brand
            HStack(spacing: 7) {
                Circle()
                    .fill(statusColor)
                    .frame(width: 9, height: 9)
                    .shadow(color: statusColor.opacity(0.85), radius: 6)
                Text("mac-cua")
                    .font(.system(size: 14, weight: .bold, design: .rounded))
                Text(store.connected ? (store.scstreamActive ? "ANE · 4K" : "ANE") : "OFFLINE")
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .glassEffect(.regular, in: .capsule)
            }

            Spacer()

            // Floating pin + Open Studio + Quit
            HStack(spacing: 6) {
                Button {
                    store.isPinned.toggle()
                } label: {
                    Image(systemName: store.isPinned ? "pin.fill" : "pin")
                        .font(.system(size: 11, weight: .semibold))
                        .frame(width: 26, height: 26)
                }
                .buttonStyle(.plain)
                .glassEffect(store.isPinned ? .regular.tint(.indigo).interactive() : .regular.interactive(), in: .circle)
                .help(store.isPinned ? "Unpin floating panel" : "Pin floating panel on top")

                Button {
                    store.openStudio()
                } label: {
                    Image(systemName: "macwindow")
                        .font(.system(size: 11, weight: .semibold))
                        .frame(width: 26, height: 26)
                }
                .buttonStyle(.plain)
                .glassEffect(.regular.interactive(), in: .circle)
                .help("Open mac-cua Studio (http://127.0.0.1:7788)")

                Button {
                    NSApp.terminate(nil)
                } label: {
                    Image(systemName: "power")
                        .font(.system(size: 11, weight: .semibold))
                        .frame(width: 26, height: 26)
                }
                .buttonStyle(.plain)
                .glassEffect(.regular.interactive(), in: .circle)
                .help("Quit mac-cua Menu Bar Assistant")
            }
        }
    }

    // MARK: Segmented Liquid Glass Tabs
    private var tabBar: some View {
        HStack(spacing: 6) {
            ForEach(AssistantTab.allCases) { tab in
                let active = store.selectedTab == tab
                Button {
                    withAnimation(.snappy(duration: 0.22)) {
                        store.selectedTab = tab
                    }
                    if tab == .mlx { store.refreshModels() }
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: tab.icon)
                            .font(.system(size: 11, weight: .semibold))
                        Text(tab.rawValue)
                            .font(.system(size: 12, weight: .semibold))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                }
                .buttonStyle(.plain)
                .glassEffect(active ? .regular.tint(.indigo).interactive() : .regular.interactive(), in: .capsule)
            }
        }
    }

    // MARK: TAB 1 — Cloud Assistant + Tactile Liquid Glass Tiles
    private var assistSection: some View {
        VStack(spacing: 10) {
            // Natural-language cloud prompt bar
            VStack(spacing: 8) {
                HStack(spacing: 8) {
                    Image(systemName: store.agentRunning ? "wand.and.stars" : "sparkles")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(store.agentRunning ? .indigo : .primary)

                    TextField("Tell mac-cua what to do…", text: $store.goalText)
                        .textFieldStyle(.plain)
                        .font(.system(size: 13))
                        .onSubmit { store.runAgentGoal() }

                    if store.agentRunning {
                        Button {
                            store.stopAgent()
                        } label: {
                            Image(systemName: "stop.circle.fill")
                                .font(.system(size: 18))
                                .foregroundStyle(.red)
                        }
                        .buttonStyle(.plain)
                    } else {
                        Button {
                            store.runAgentGoal()
                        } label: {
                            Image(systemName: "arrow.up.circle.fill")
                                .font(.system(size: 19))
                                .foregroundStyle(store.goalText.trimmingCharacters(in: .whitespaces).isEmpty ? Color.secondary : Color.accentColor)
                        }
                        .buttonStyle(.plain)
                        .disabled(store.goalText.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 16))

                // Cloud provider selector pills + Vision + optional API key button
                HStack(spacing: 5) {
                    Menu {
                        ForEach(CLOUD_PROVIDERS) { p in
                            Button("\(p.name) (\(p.defaultModel))") {
                                store.selectProvider(p.id)
                            }
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "cloud.fill").font(.system(size: 10))
                            Text(CLOUD_PROVIDERS.first(where: { $0.id == store.providerId })?.name ?? store.providerId)
                                .font(.system(size: 11, weight: .semibold))
                            Image(systemName: "chevron.down").font(.system(size: 8))
                        }
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                    }
                    .buttonStyle(.plain)
                    .glassEffect(.regular.interactive(), in: .capsule)

                    TextField("model", text: $store.modelName)
                        .textFieldStyle(.plain)
                        .font(.system(size: 11, design: .monospaced))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .glassEffect(.regular, in: .capsule)

                    Button {
                        store.attachVision.toggle()
                    } label: {
                        Image(systemName: store.attachVision ? "photo.fill" : "photo")
                            .font(.system(size: 11))
                            .frame(width: 24, height: 24)
                    }
                    .buttonStyle(.plain)
                    .glassEffect(store.attachVision ? .regular.tint(.cyan).interactive() : .regular.interactive(), in: .circle)
                    .help("Attach live screenshot (VLM Vision mode)")

                    let keyReady = store.hasConfiguredKey(for: store.providerId)
                    Button {
                        withAnimation(.snappy(duration: 0.18)) { store.showApiKeyField.toggle() }
                    } label: {
                        Image(systemName: keyReady ? "key.fill" : "key")
                            .font(.system(size: 11))
                            .frame(width: 24, height: 24)
                    }
                    .buttonStyle(.plain)
                    .glassEffect(keyReady ? .regular.tint(.green).interactive() : .regular.interactive(), in: .circle)
                    .help("Set cloud API key for this session")
                }

                if store.showApiKeyField {
                    SecureField("Paste \(store.providerId.uppercased()) API key (memory-only)…", text: $store.apiKeyOverride)
                        .textFieldStyle(.plain)
                        .font(.system(size: 11, design: .monospaced))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .glassEffect(.regular, in: .rect(cornerRadius: 10))
                }
            }

            // Live Agent trace card (appears when running or after a run)
            if !store.agentTraceLines.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("AGENT TRACE")
                            .font(.system(size: 9, weight: .bold, design: .monospaced))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(store.agentStepText)
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundStyle(store.agentRunning ? .indigo : .secondary)
                    }
                    ForEach(Array(store.agentTraceLines.enumerated()), id: \.offset) { _, line in
                        Text(line)
                            .font(.system(size: 11, design: .monospaced))
                            .lineLimit(2)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .glassEffect(.regular, in: .rect(cornerRadius: 14))
            }

            // 2x2 Tactile Liquid Glass Control Tiles
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                glassTile(
                    icon: store.observing ? "rays" : "eye.fill",
                    title: "Observe",
                    subtitle: store.lastFrameMs > 0 ? "\(String(format: "%.0f", store.lastFrameMs)) ms · \(store.frontApp)" : store.frontApp,
                    tint: .cyan,
                    active: store.observing
                ) {
                    store.observeNow()
                }

                glassTile(
                    icon: store.isRecording ? "stop.circle.fill" : "record.circle.fill",
                    title: store.isRecording ? "Recording" : "Record Demo",
                    subtitle: store.isRecording ? "\(store.recordedSteps) steps live" : "\(store.episodeCount) saved",
                    tint: .red,
                    active: store.isRecording
                ) {
                    store.toggleRecording()
                }

                glassTile(
                    icon: store.killTripped ? "exclamationmark.octagon.fill" : "hand.raised.fill",
                    title: store.killTripped ? "HALTED" : "Kill Switch",
                    subtitle: store.killTripped ? "Click to resume" : "ARMED · ⌃⌥⌘⎋",
                    tint: store.killTripped ? .red : .green,
                    active: store.killTripped
                ) {
                    store.toggleKillSwitch()
                }

                glassTile(
                    icon: "grid",
                    title: "Grid \(store.gridPresets[store.gridPresetIdx].short)",
                    subtitle: "\(store.gridRange) · \(store.gridSpecText) micro",
                    tint: .indigo,
                    active: false
                ) {
                    store.cycleGridPreset()
                }
            }
        }
    }

    // MARK: TAB 2 — Quick Vision, Cell Click/Zoom & 1-Click Teach Icon
    private var visionSection: some View {
        VStack(spacing: 9) {
            HStack(spacing: 6) {
                TextField("Cell or @ref (e.g. M7.13 or u5)", text: $store.cellInput)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12, design: .monospaced))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .glassEffect(.regular, in: .capsule)

                Button("Zoom") { store.clickOrZoomCell(zoom: true) }
                    .buttonStyle(.glass)
                    .controlSize(.small)
                Button("Click") { store.clickOrZoomCell(zoom: false) }
                    .buttonStyle(.glassProminent)
                    .controlSize(.small)
            }

            HStack(spacing: 6) {
                TextField("Teach icon label (e.g. deploy)", text: $store.teachLabelInput)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .glassEffect(.regular, in: .capsule)

                Button {
                    store.teachCellIcon()
                } label: {
                    Label("Teach", systemImage: "plus.viewfinder")
                        .font(.system(size: 11, weight: .semibold))
                }
                .buttonStyle(.glass)
                .controlSize(.small)
            }

            HStack {
                Text("LIVE ELEMENTS (\(store.elements.count)) · \(store.customIconsCount) CUSTOM")
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Refresh") { store.observeNow() }
                    .buttonStyle(.glass)
                    .controlSize(.mini)
            }

            ScrollView {
                LazyVStack(spacing: 4) {
                    if store.elements.isEmpty {
                        Text("Click Observe or Refresh to scan the live 4K screen.")
                            .font(.system(size: 11))
                            .foregroundStyle(.secondary)
                            .padding(.vertical, 16)
                    } else {
                        ForEach(store.elements) { el in
                            Button {
                                store.clickElement(ref: el.ref)
                            } label: {
                                HStack(spacing: 6) {
                                    Text("@\(el.ref)")
                                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                                        .foregroundStyle(.indigo)
                                        .frame(width: 34, alignment: .leading)
                                    Text(el.cell)
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundStyle(.cyan)
                                        .frame(width: 32, alignment: .leading)
                                    Text(el.label.isEmpty ? el.role : el.label)
                                        .font(.system(size: 11))
                                        .lineLimit(1)
                                    Spacer()
                                    Text(el.source)
                                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(.secondary)
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 5)
                            }
                            .buttonStyle(.plain)
                            .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 9))
                        }
                    }
                }
            }
            .frame(height: 155)
        }
    }

    // MARK: TAB 3 — Shadow Recorder & MLX Policy Runner
    private var mlxSection: some View {
        VStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Text("SHADOW RECORDER (CGEVENTTAP)")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text("\(store.episodeCount) episodes")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                HStack(spacing: 6) {
                    TextField("Task slug…", text: $store.recTaskName)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12, design: .monospaced))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .glassEffect(.regular, in: .capsule)

                    Button {
                        store.toggleRecording()
                    } label: {
                        Label(store.isRecording ? "Stop (\(store.recordedSteps))" : "Record", systemImage: store.isRecording ? "stop.fill" : "record.circle")
                            .font(.system(size: 11, weight: .semibold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                    }
                    .buttonStyle(.plain)
                    .glassEffect(store.isRecording ? .regular.tint(.red).interactive() : .regular.interactive(), in: .capsule)
                }
            }
            .padding(10)
            .glassEffect(.regular, in: .rect(cornerRadius: 15))

            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Text("MLX POLICY RUNNER (M6 GPU)")
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button { store.refreshModels() } label: { Image(systemName: "arrow.clockwise").font(.system(size: 10)) }
                        .buttonStyle(.plain)
                }

                if store.trainedModels.isEmpty {
                    Text("No MLX models yet — record a demo & train in Studio.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                } else {
                    HStack(spacing: 6) {
                        Picker("", selection: $store.selectedModel) {
                            ForEach(store.trainedModels) { m in
                                let msTxt = m.inferMs.map { String(format: " · %.2fms", $0) } ?? ""
                                Text("\(m.name) (\(m.grid)\(msTxt))").tag(m.name)
                            }
                        }
                        .labelsHidden()

                        Toggle("Live", isOn: $store.mlxLiveClicks)
                            .toggleStyle(.checkbox)
                            .font(.system(size: 11))
                    }

                    HStack(spacing: 8) {
                        Button {
                            store.mlxRunning ? store.stopMLX() : store.runMLXPolicy()
                        } label: {
                            Label(store.mlxRunning ? "Stop Policy" : "Run Policy", systemImage: store.mlxRunning ? "stop.fill" : "play.fill")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.glassProminent)
                        .controlSize(.small)
                    }
                }

                if !store.mlxTraceLines.isEmpty {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(Array(store.mlxTraceLines.enumerated()), id: \.offset) { _, line in
                            Text(line)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                    }
                    .padding(.top, 2)
                }
            }
            .padding(10)
            .glassEffect(.regular, in: .rect(cornerRadius: 15))
        }
    }

    // MARK: Footer Status Bar
    private var footerBar: some View {
        HStack(spacing: 6) {
            Text(store.statusLine)
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.tail)
            Spacer()
            Text("AX:\(store.axTrusted ? "ON" : "OFF") SR:\(store.srGranted ? "ON" : "OFF")")
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(.tertiary)
        }
        .padding(.horizontal, 4)
    }

    private var statusColor: Color {
        if !store.connected { return .orange }
        if store.killTripped { return .red }
        if store.isRecording { return .red }
        if store.agentRunning { return .indigo }
        return .green
    }

    private func glassTile(icon: String, title: String, subtitle: String, tint: Color, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Image(systemName: icon)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(active ? .white : tint)
                    Spacer()
                }
                Text(title)
                    .font(.system(size: 12.5, weight: .semibold))
                    .lineLimit(1)
                Text(subtitle)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(11)
        }
        .buttonStyle(.plain)
        .glassEffect(active ? .regular.tint(tint).interactive() : .regular.interactive(), in: .rect(cornerRadius: 16))
    }
}

// MARK: - Key-Capable Floating Liquid Glass NSPanel + Menu Bar Controller

final class FloatingGlassPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

@MainActor
final class MenuBarController: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem!
    private var panel: FloatingGlassPanel!
    private var store: AssistantStore!
    private var globalClickMonitor: Any?
    private var localKeyMonitor: Any?

    func applicationDidFinishLaunching(_ notification: Notification) {
        store = AssistantStore()

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = statusItem.button {
            btn.image = NSImage(systemSymbolName: "sparkles.rectangle.stack", accessibilityDescription: "mac-cua")
            btn.image?.isTemplate = true
            btn.target = self
            btn.action = #selector(togglePanel)
            btn.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }

        store.onMenuBadgeChange = { [weak self] in
            self?.updateStatusIcon()
        }

        buildPanel()
        // Show immediately on first launch so the user sees the Liquid Glass assistant right away!
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in
            self?.showPanel()
        }
    }

    private func buildPanel() {
        let initialRect = NSRect(x: 0, y: 0, width: 392, height: 360)
        panel = FloatingGlassPanel(
            contentRect: initialRect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.isMovableByWindowBackground = true

        if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView(frame: initialRect)
            glass.cornerRadius = 24
            glass.autoresizingMask = [.width, .height]

            let hosting = NSHostingView(rootView: LiquidGlassAssistantView(
                store: store,
                onClose: { [weak self] in self?.hidePanel() },
                onHeightChange: { [weak self] newH in self?.resizeKeepingTopEdge(newH) }
            ))
            hosting.translatesAutoresizingMaskIntoConstraints = false
            glass.contentView = hosting
            panel.contentView = glass
        }

        localKeyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] ev in
            if ev.keyCode == 53 { // Esc dismisses panel
                self?.hidePanel()
                return nil
            }
            return ev
        }
    }

    private func updateStatusIcon() {
        guard let btn = statusItem.button else { return }
        if store.killTripped {
            btn.image = NSImage(systemSymbolName: "hand.raised.fill", accessibilityDescription: "mac-cua halted")
            btn.title = " HALT"
        } else if store.isRecording {
            btn.image = NSImage(systemSymbolName: "record.circle.fill", accessibilityDescription: "mac-cua recording")
            btn.title = " REC \(store.recordedSteps)"
        } else if store.agentRunning {
            btn.image = NSImage(systemSymbolName: "wand.and.stars", accessibilityDescription: "mac-cua agent running")
            btn.title = " AI"
        } else {
            btn.image = NSImage(systemSymbolName: "sparkles.rectangle.stack", accessibilityDescription: "mac-cua")
            btn.title = ""
        }
        btn.image?.isTemplate = !(store.killTripped || store.isRecording)
    }

    @objc private func togglePanel() {
        if panel.isVisible {
            hidePanel()
        } else {
            showPanel()
        }
    }

    private func showPanel() {
        store.refreshStatus()
        // Fit panel tightly to SwiftUI content height
        if let content = panel.contentView {
            content.layoutSubtreeIfNeeded()
            let fit = content.fittingSize
            let targetW = max(392, fit.width)
            let targetH = max(280, min(620, fit.height))
            panel.setContentSize(NSSize(width: targetW, height: targetH))
        }

        // Anchor directly below the menu bar status item
        if let btn = statusItem.button, let btnWin = btn.window {
            let btnFrame = btnWin.frame
            let scr = btnWin.screen?.visibleFrame ?? NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1920, height: 1080)
            let px = min(scr.maxX - panel.frame.width - 10, max(scr.minX + 10, btnFrame.midX - panel.frame.width * 0.5))
            let py = btnFrame.minY - panel.frame.height - 6
            panel.setFrameOrigin(NSPoint(x: px, y: py))
        }

        panel.alphaValue = 0.0
        panel.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.16
            panel.animator().alphaValue = 1.0
        }

        if globalClickMonitor == nil {
            globalClickMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
                Task { @MainActor in
                    guard let self = self, self.panel.isVisible, !self.store.isPinned else { return }
                    let loc = NSEvent.mouseLocation
                    if !self.panel.frame.contains(loc) {
                        if let btnWin = self.statusItem.button?.window, btnWin.frame.contains(loc) { return }
                        self.hidePanel()
                    }
                }
            }
        }
    }

    private func resizeKeepingTopEdge(_ rawHeight: CGFloat) {
        guard panel != nil, rawHeight > 120 else { return }
        let targetH = min(640, max(240, ceil(rawHeight)))
        let cur = panel.frame
        if abs(cur.height - targetH) < 1.5 { return }
        let newFrame = NSRect(x: cur.origin.x, y: cur.maxY - targetH, width: 392, height: targetH)
        panel.setFrame(newFrame, display: true, animate: panel.isVisible)
    }

    private func hidePanel() {
        if let mon = globalClickMonitor {
            NSEvent.removeMonitor(mon)
            globalClickMonitor = nil
        }
        panel.orderOut(nil)
    }
}

// MARK: - Entry Point

MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory) // Menu bar agent only (no Dock icon!)
    let delegate = MenuBarController()
    app.delegate = delegate
    app.run()
}

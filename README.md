# mac-cua — Universal Apple Silicon ANE-Fuse Computer-Use Engine

High-speed, local-first macOS perception, actuation, cloud agent, and MLX policy platform engineered specifically for Apple Silicon (Neural Engine + Metal GPU + `ScreenCaptureKit` + `AXObserver` + `CGEventTap` + macOS Liquid Glass). Designed to plug cleanly into **any** system — cloud LLM/VLM agents, MCP hosts, Python/Node apps, scripts, or custom MLX policies.

---

## Verified Benchmarks (Apple M6 VM, 1600×1200, `tests/benchmark_suite.py`)

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **`ax_only` (warm `AXObserver`)** | **`0.7 ms`** p50 (**1,390 FPS**) | Push-invalidated Accessibility cache, no capture |
| **`fast` mode (warm cache)** | **`117 ms`** p50 (**8.6 FPS**) | `~25 ms` SCK capture + `58 ms` detect/OCR/classify parallel wall |
| **`fast` (cold full pipeline)** | **`847 ms`** p50 | First-call SigLIP classification of all icons |
| **`fast` + ML (`768-d` + `14×24×9`)** | **`130 ms`** p50 | Full state embeddings + spatial grid tensor |
| **`tiled` 4K (warm dirty-grid)** | **`69 ms`** p50 (**14.6 FPS**) | `.accurate` OCR on dirty tiles only |
| **Cell `5×5` Micro-Zoom** | **`149 ms`** p50 | Zoomed crop, detect+OCR on one cell |
| **118-Class Icon Grounding** | **`98.6%` Top-1 / `100%` Neg Rej** | 212 positives, 12 negatives, live `teach_icon` |
| **IPC & Actuation** | **`0.06 ms` IPC · `5.4 ms` AXPress** | `48 ms` CGEvent click, `136 chars/sec` keycodes |
| **Custom MLX Policy Inference** | **`0.93 ms`** p50 | Live rollout ≈8.5 closed-loop FPS |
| **100-Frame 4-Client Endurance** | **100/100 · `0` errors** | `+7 MB` RSS delta across 100 mixed-mode observes |

> On bare-metal Macs with Metal-backed `SCStream` frame delivery, the warm `fast` path drops well under ~60 ms; the numbers above include ~25 ms one-shot capture since a paravirtualized display delivers frames slowly. The daemon treats frames older than 600 ms as stale and recaptures, so observations always reflect the real screen.

---

## Architecture

* **`daemon/mac-cua-daemon.swift` → `bin/mac-cua-daemon`**: Persistent headless Swift 6 daemon (`flock` singleton lock, self-healing `SCStream` zero-copy ring buffer, `CIContext(mtlDevice:)` GPU downscaling, `AXObserver` push cache, `OmniParserDetector` W8A16 ANE, Apple Vision OCR, `SigLIP2-Base` 118-class + custom few-shot prototype bank, `CGEventTap` hardware kill switch + passive Shadow Demonstration Recorder).
* **`menubar/MacCUAMenuBar.swift` → `bin/MacCUA.app`**: Native macOS 26/27 **Liquid Glass Menu Bar Assistant** (`NSGlassEffectView` + SwiftUI `GlassEffectContainer`, `LSUIElement`, direct POSIX `/tmp/mac-cua.sock` IPC) with Cloud Assist, Vision Inspector, Shadow Recorder, Grid switcher, Kill Switch, and MLX policy runner.
* **Configurable Coarse-to-Fine Grid**: Default **`24×14` (`A1–X14`, `80×77.1 pt`) + `5×5` micro-cells (`.1–.25`, `16×15.4 pt`)**, switchable live to `16×9`, `32×18` (`A1–AF18`), or custom dimensions, plus continuous `(cell_dx, cell_dy) ∈ [0, 1]` offsets for 1-pixel precision.
* **Atomic `click_and_verify`**: Checks both `AXObserver` push events and local box-filtered visual delta; on a miss, automatically crops a centered `200×200 pt` native-4K patch around the target, snaps to the nearest visual button center, and retries with hardware `CGEvent`.
* **`ui/server.py` + `ui/index.html` (mac-cua Studio & LAN/WS Bridge)**: Live visual inspector (`Elements`, `Agent`, `MLX`, `Stats`, `SDK`), 1-click `Teach Icon`, `Click+Verify`, multi-monitor selector, Shadow Recorder + MLX trainer/runner, and Bearer-authenticated HTTP + RFC 6455 WebSocket (`/ws`) JSON-RPC bridge.
* **`agent/loop.py`**: Cloud-first autonomous agent pilot (**DeepSeek Official API** `deepseek-flash` / `deepseek-v4-pro`, `gemini`, `anthropic`, `openrouter`, `openai`, plus optional `ollama`): model-emitted `plan` sub-goals, SigLIP `state_delta` + element-set stuck detection with an LLM recovery coach, independent done-verification (observation + clipboard + trace evidence), `clipboard_get`/`clipboard_set`/`apps`/`batch` actions, `5×5` auto-zoom, `click_and_verify`, vision screenshot attachment (`--vision`), mid-task `teach_icon` escape hatch, and hardware kill switch checks every step. Flags: `--no-verify`, `--no-reflect`, `--status-file` (live JSON progress), `--trace-file` (full step trace for debugging / MLX replay).
* **`ml/` (`dataset.py`, `policy.py`, `train.py`, `runner.py`)**: Apple MLX behavioral-cloning pipeline training CoordConv + FiLM spatial pointer policies from passive `CGEventTap` recordings — or from the pilot's own runs via `agent/loop.py --record-dir`, closing a self-improvement loop (pilot → episode → train → local policy).
* **`agent/voice.py` (Voice Assistant)**: Talk to your Mac. On-device `mlx-whisper` STT (energy-VAD hands-free or `--ptt`), an LLM router that either chats back or hands a self-contained goal to the computer-use pilot, and spoken replies via the native `say` voice. `mac-cua voice` — every utterance can drive the desktop end-to-end; `--record` archives each voice-run task into the training corpus.

---

## Build & Install

Requirements: macOS 15+ on Apple Silicon, Xcode Command Line Tools (`swiftc`, `xcrun coremlcompiler`), Python ≥ 3.10. Grant `bin/mac-cua-daemon` **Accessibility** and **Screen Recording** in System Settings → Privacy & Security.

```bash
# 1. Compile the Swift daemon and Liquid Glass menu bar app
chmod +x scripts/build.sh scripts/setup_models.sh
./scripts/build.sh

# 2. Download OmniParser-v2.0 + SigLIP2 weights and build the CoreML bundles
#    (creates .venv-models/, writes models/*.mlmodelc)
./scripts/setup_models.sh
#    Without models the daemon still runs with AX + Vision OCR only;
#    `status` reports models_loaded / models_missing. Custom dir:
#    MAC_CUA_MODELS_DIR=/path/to/models

# 3. Install the Python SDK (editable) & put `mac-cua` on PATH
python3 -m venv .venv && .venv/bin/pip install -e .[ml]
ln -sf "$(pwd)/bin/mac-cua" ~/.local/bin/mac-cua
```

---

## Quick Start

```bash
mac-cua menubar                   # Launch the native Liquid Glass Menu Bar Assistant
mac-cua ui                        # Launch daemon + Studio UI at http://127.0.0.1:7788
mac-cua bridge --port 7788        # Expose Bearer-authenticated LAN HTTP + WebSocket (/ws)
mac-cua status                    # Health, SCStream, AXObserver, kill switch, grid, screens
mac-cua observe tiled             # Full 4K dirty-tile observation
mac-cua grid 32x18                # Switch grid preset (16x9 | 24x14 | 32x18)
mac-cua teach deploy u12          # 1-click custom icon teaching (~7ms, persisted)
mac-cua stop                      # Cleanly stop the resident daemon
```

### Python SDK (Local Unix Socket or Remote LAN Bridge)
```python
from mac_cua import MacCUA

# Local (0.02 ms Unix socket)
with MacCUA() as mac:
    obs = mac.observe(mode="fast")
    mac.click_and_verify(ref="u5")
    mac.click(cell="M7.13")                          # 5x5 micro-cell (~16pt)
    mac.click(cell="M7", cell_dx=0.42, cell_dy=0.61) # 1px continuous offset
    mac.teach_icon("custom_btn", ref="u12")

# Remote LAN / Docker container (Bearer token auth)
with MacCUA(url="http://<mac-ip>:7788", token="YOUR_TOKEN") as mac:
    obs = mac.observe(mode="fast")
```

### Node.js ESM SDK
```js
import { MacCUA } from "./sdk/js/mac-cua.mjs";
const mac = new MacCUA();
const obs = await mac.observe({ mode: "tiled" });
await mac.clickAndVerify({ ref: "u1" });
await mac.close();
```

### Universal MCP Server (19 Tools)
Install into `~/.omp/agent/mcp.json` and Claude Desktop via `mac-cua mcp-install` (or print config via `mac-cua mcp-config`):
`cua_status`, `cua_observe`, `cua_apps`, `cua_focus`, `cua_click`, `cua_click_and_verify`, `cua_move`, `cua_mouse_hold`, `cua_drag`, `cua_scroll`, `cua_type`, `cua_key`, `cua_clipboard`, `cua_wait_for_change`, `cua_batch`, `cua_kill_switch`, `cua_teach_icon`, `cua_task`, `cua_record`.

`cua_task` hands the resident **pilot** a natural-language goal — it runs the full observe→plan→act→verify agent loop (plan tracking, stuck detection + recovery, strict completion verifier) and returns `ok`, `stop_reason`, `steps`, `summary`, `plan`, and the full trace. Any MCP client can delegate whole tasks instead of driving clicks itself. Optional `status_file`/`trace_file` paths (sandboxed to `~/.mac-cua` or the temp dir) stream live progress and persist the run.

### Cloud Autonomous Agent Loop
Store credentials in `~/.mac-cua/.env` (`chmod 600`) or export in your shell:
```bash
export DEEPSEEK_API_KEY=...   # Official API (deepseek-flash / deepseek-v4-pro)
# Or: GEMINI_API_KEY / ANTHROPIC_API_KEY / OPENROUTER_API_KEY / OPENAI_API_KEY

mac-cua agent "Open Calculator and compute (84 + 16) * 7" --vision
mac-cua agent "Open Calculator and compute (84 + 16) * 7" --provider deepseek --model deepseek-flash --vision
```
Or trigger tasks directly from the **Liquid Glass Menu Bar Assistant** (`mac-cua menubar`) or **mac-cua Studio** (`http://127.0.0.1:7788/`).

### Voice Assistant
```bash
.venv/bin/pip install sounddevice mlx-whisper   # mic capture + on-device STT
mac-cua voice            # hands-free: speaks when it hears you, answers or acts
mac-cua voice --ptt      # push-to-talk instead of auto-VAD
```
Say "open Calculator and compute 12 times 8" and the pilot runs it on screen; ask a question and it just answers. Grant **Microphone** permission to your terminal on first run.

### Shadow Recorder & Custom MLX Policy Training
```bash
mac-cua record start my_task      # Use your Mac normally (captures 14x24x9 + 768-d + exact cell/dx/dy)
mac-cua record stop
mac-cua train --name my_policy --task my_task --epochs 120
mac-cua run-policy --model my_policy --max-steps 20           # Safe dry-run preview
mac-cua run-policy --model my_policy --max-steps 20 --live    # Live closed-loop actuation
```

The cloud pilot records its own runs too — `mac-cua agent "goal" --record` (or `--record-dir <dir>`, or `record_dir` on `cua_task`) writes each run as a training episode under `~/.mac-cua/datasets/<ts>-<slug>` — the default directory `mac-cua train` reads, so every pilot run grows the corpus with zero extra flags. `run-policy --app <name>` focuses the app the policy was trained on before stepping.

### Safety & Optional Login Auto-Start
* **OS Hardware Kill Switch:** Press **`Ctrl+Opt+Cmd+Esc`** anytime (or jerk the mouse `> 280 px` during a batch, or click **Kill Switch** in Studio / Menu Bar) to immediately abort in-flight batches and lock all actuation RPCs (`423 Locked`) until reset.
* **Protected App Denylist:** Keychain Access, Passwords, 1Password, Bitwarden, LastPass, KeePassXC, and Wallet are blocked from focus, observation, actuation, and recording.
* **Optional `launchd` Auto-Start:** Add `bin/mac-cua-daemon` once in *System Settings → Privacy & Security → Accessibility & Screen Recording*, then run `mac-cua service install` (`mac-cua service uninstall` to remove).

---

## Test Suites
```bash
.venv/bin/python tests/test_all.py         # Core daemon, Python/Node SDKs, 19-tool MCP, live Calculator
.venv/bin/python tests/gauntlet_test.py    # 7-stage adversarial gauntlet (zero-AX canvas, endurance, MLX, WS, live cloud agent)
.venv/bin/python tests/benchmark_suite.py  # Statistical latency, accuracy & memory benchmark
.venv/bin/python tests/pilot_battery.py    # Pilot reliability battery: real multi-step tasks, verified completion rate
.venv/bin/python tests/pilot_battery.py --record-dir ~/.mac-cua/datasets
                                          # ...and record every run as an MLX training episode
```
Gauntlet stage 4 runs the live agent loop; export `DEEPSEEK_API_KEY` (or `GEMINI_API_KEY`/`ANTHROPIC_API_KEY`/`OPENAI_API_KEY`) first — it degrades gracefully without a key.

# mac-cua — Universal Apple Silicon ANE-Fuse Computer-Use Engine

High-speed, local-first macOS perception, actuation, cloud agent, and MLX policy platform engineered specifically for Apple Silicon (Neural Engine + Metal GPU + `ScreenCaptureKit` + `AXObserver` + `CGEventTap` + macOS Liquid Glass). Designed to plug cleanly into **any** system — cloud LLM/VLM agents, MCP hosts, Python/Node apps, scripts, or custom MLX policies.

---

## Verified Apple M6 Benchmarks (4K `3840×2160`)

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **`fast` mode (warm Metal GPU)** | **`32.3 ms`** p50 (**31.0 FPS**) | `1.7 ms` Metal `CIContext` capture + `0 ms` `AXObserver` cache |
| **`fast` + ML (`768-d` + `14×24×9`)** | **`33.2 ms`** p50 (**30.1 FPS**) | Full state embeddings + spatial grid tensor |
| **`tiled` 4K (warm dirty-grid)** | **`50.1 ms`** p50 (**20.0 FPS**) | `0.0 ms` zero-copy `SCStream`, `.accurate` OCR on dirty tiles |
| **Cell `5×5` Micro-Zoom (`M7`)** | **`17.5 ms`** p50 (**57.1 FPS**) | Native 4K crop (`16×15.4 pt` precision on `1920×1080`) |
| **`ax_only` (warm `AXObserver`)** | **`0.3 ms`** p50 (**3,338 FPS**) | Push-invalidated Accessibility cache |
| **118-Class Icon Grounding** | **`99.5%` Top-1 / `100%` Neg Rej** | 106 Light+Dark SF Symbols + 12 negative classes + live `teach_icon` (`~7 ms`) |
| **IPC & Actuation** | **`0.02 ms` IPC · `1.46 ms` AXPress** | `0.04 ms` cursor move, `158 chars/sec` hardware keycodes |
| **Custom MLX Policy Inference** | **`0.27–0.46 ms`** (M6 GPU) | CoordConv + FiLM + Bilinear Spatial Pointer + continuous `(dx, dy)` |
| **100-Frame 4-Client Endurance** | **100/100 · `0` errors · `~197 MB` RSS** | `+24 MB` steady-state delta, zero `SCStream` starvation |

---

## Architecture

* **`daemon/mac-cua-daemon.swift` → `bin/mac-cua-daemon`**: Persistent headless Swift 6 daemon (`flock` singleton lock, self-healing `SCStream` zero-copy ring buffer, `CIContext(mtlDevice:)` GPU downscaling, `AXObserver` push cache, `OmniParserDetector` W8A16 ANE, Apple Vision OCR, `SigLIP2-Base` 118-class + custom few-shot prototype bank, `CGEventTap` hardware kill switch + passive Shadow Demonstration Recorder).
* **`menubar/MacCUAMenuBar.swift` → `bin/MacCUA.app`**: Native macOS 26/27 **Liquid Glass Menu Bar Assistant** (`NSGlassEffectView` + SwiftUI `GlassEffectContainer`, `LSUIElement`, direct POSIX `/tmp/mac-cua.sock` IPC) with Cloud Assist, Vision Inspector, Shadow Recorder, Grid switcher, Kill Switch, and MLX policy runner.
* **Configurable Coarse-to-Fine Grid**: Default **`24×14` (`A1–X14`, `80×77.1 pt`) + `5×5` micro-cells (`.1–.25`, `16×15.4 pt`)**, switchable live to `16×9`, `32×18` (`A1–AF18`), or custom dimensions, plus continuous `(cell_dx, cell_dy) ∈ [0, 1]` offsets for 1-pixel precision.
* **Atomic `click_and_verify`**: Checks both `AXObserver` push events and local box-filtered visual delta; on a miss, automatically crops a centered `200×200 pt` native-4K patch around the target, snaps to the nearest visual button center, and retries with hardware `CGEvent`.
* **`ui/server.py` + `ui/index.html` (mac-cua Studio & LAN/WS Bridge)**: Live visual inspector (`Elements`, `Agent`, `MLX`, `Stats`, `SDK`), 1-click `Teach Icon`, `Click+Verify`, multi-monitor selector, Shadow Recorder + MLX trainer/runner, and Bearer-authenticated HTTP + RFC 6455 WebSocket (`/ws`) JSON-RPC bridge.
* **`agent/loop.py`**: Cloud-first autonomous natural-language agent loop (**DeepSeek Official API** `deepseek-flash` / `deepseek-v4-pro`, `gemini`, `anthropic`, `openrouter`, `openai`, plus optional `ollama`) with `@uN` scene graphs, `5×5` auto-zoom, `click_and_verify`, vision screenshot attachment (`--vision`), and hardware kill switch checks every step.
* **`ml/` (`dataset.py`, `policy.py`, `train.py`, `runner.py`)**: Apple MLX behavioral-cloning pipeline training CoordConv + FiLM spatial pointer policies from passive `CGEventTap` recordings.

---

## Build & Install

```bash
# 1. Compile the Swift daemon and Liquid Glass menu bar app
chmod +x scripts/build.sh
./scripts/build.sh

# 2. Install the Python SDK (editable) & put `mac-cua` on PATH
pip install -e .
ln -sf "$(pwd)/bin/mac-cua" ~/.local/bin/mac-cua

# 3. (Optional) Place or symlink compiled CoreML bundles into models/:
#    models/OmniParserDetector.mlmodelc
#    models/SigLIP2Image.mlmodelc
#    models/SigLIP2Text.mlmodelc
#    (or point MAC_CUA_MODELS_DIR=/path/to/models)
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

### Universal MCP Server (18 Tools)
Install into `~/.omp/agent/mcp.json` and Claude Desktop via `mac-cua mcp-install` (or print config via `mac-cua mcp-config`):
`cua_status`, `cua_observe`, `cua_apps`, `cua_focus`, `cua_click`, `cua_click_and_verify`, `cua_move`, `cua_mouse_hold`, `cua_drag`, `cua_scroll`, `cua_type`, `cua_key`, `cua_clipboard`, `cua_wait_for_change`, `cua_batch`, `cua_kill_switch`, `cua_teach_icon`, `cua_record`.

### Cloud Autonomous Agent Loop
Store credentials in `~/.mac-cua/.env` (`chmod 600`) or export in your shell:
```bash
export DEEPSEEK_API_KEY=...   # Official API (deepseek-flash / deepseek-v4-pro)
# Or: GEMINI_API_KEY / ANTHROPIC_API_KEY / OPENROUTER_API_KEY / OPENAI_API_KEY

mac-cua agent "Open Calculator and compute (84 + 16) * 7" --vision
mac-cua agent "Open Calculator and compute (84 + 16) * 7" --provider deepseek --model deepseek-flash --vision
```
Or trigger tasks directly from the **Liquid Glass Menu Bar Assistant** (`mac-cua menubar`) or **mac-cua Studio** (`http://127.0.0.1:7788/`).

### Shadow Recorder & Custom MLX Policy Training
```bash
mac-cua record start my_task      # Use your Mac normally (captures 14x24x9 + 768-d + exact cell/dx/dy)
mac-cua record stop
mac-cua train --name my_policy --task my_task --epochs 120
mac-cua run-policy --model my_policy --max-steps 20           # Safe dry-run preview
mac-cua run-policy --model my_policy --max-steps 20 --live    # Live closed-loop actuation
```

### Safety & Optional Login Auto-Start
* **OS Hardware Kill Switch:** Press **`Ctrl+Opt+Cmd+Esc`** anytime (or jerk the mouse `> 280 px` during a batch, or click **Kill Switch** in Studio / Menu Bar) to immediately abort in-flight batches and lock all actuation RPCs (`423 Locked`) until reset.
* **Protected App Denylist:** Keychain Access, Passwords, 1Password, Bitwarden, LastPass, KeePassXC, and Wallet are blocked from focus, observation, actuation, and recording.
* **Optional `launchd` Auto-Start:** Add `bin/mac-cua-daemon` once in *System Settings → Privacy & Security → Accessibility & Screen Recording*, then run `mac-cua service install` (`mac-cua service uninstall` to remove).

---

## Test Suites
```bash
python3 tests/test_all.py          # Core daemon, Python/Node SDKs, 18-tool MCP, live Calculator
python3 tests/gauntlet_test.py     # 7-stage adversarial stress gauntlet (zero-AX canvas, endurance, MLX, WS)
python3 tests/benchmark_suite.py   # Full M6 statistical latency, accuracy & memory benchmark
```

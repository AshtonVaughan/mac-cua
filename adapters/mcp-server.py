#!/usr/bin/env python3
"""Universal MCP stdio adapter for mac-cua (Apple Silicon ANE-Fuse Computer Use).

Mounts cleanly into any MCP client (OMP, BountyHound, Claude Desktop, Cursor,
Antigravity) and talks to the resident Swift 6 `mac-cua-daemon` over Unix socket.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sdk" / "python"))
from mac_cua import MacCUA  # noqa: E402

client: MacCUA | None = None


def _client() -> MacCUA:
    """Create the daemon client on first use — importing this module (or an
    MCP host scanning it) must not spawn the daemon."""
    global client
    if client is None:
        client = MacCUA(auto_start=True)
    return client

TOOLS = [
    {
        "name": "cua_status",
        "description": "Daemon health, loaded ANE models, SCStream ring buffer, AXObserver stats, kill switch status, TCC permissions, screens, and frontmost app.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cua_observe",
        "description": (
            "Observe the live macOS screen or app via parallel ANE-Fuse (AXObserver-cached AXUIElement + Apple Vision OCR + "
            "OmniParserDetector + cached SigLIP2 118-class icon/negative classifier) backed by zero-copy SCStream. "
            "Supports mode='tiled' (2x2 dirty-tile high-res grid), configurable grid (default 24x14 A1..X14 + 5x5 micro-cells ~16pt; "
            "presets '16x9', '24x14', '32x18'), optional 'cell' zoom (e.g. 'J5' -> J5.1..J5.25), "
            "and include_grid_tensor / include_embeddings for ML."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["fast", "tiled", "accurate", "dense", "ax_only", "ocr_only"], "default": "fast"},
                "app": {"type": "string"},
                "window_id": {"type": "integer"},
                "display_index": {"type": "integer", "description": "Display index for multi-monitor setups (default 0)."},
                "cell": {"type": "string", "description": "Optional coarse grid cell to zoom into (e.g. 'J5' -> micro-grid J5.1..J5.25)."},
                "grid_preset": {"type": "string", "enum": ["16x9", "24x14", "24x14x4", "32x18", "32x18x5"], "description": "Grid preset (default 24x14 + 5x5 micro)."},
                "grid_cols": {"type": "integer", "description": "Custom coarse columns (4..64)."},
                "grid_rows": {"type": "integer", "description": "Custom coarse rows (4..48)."},
                "micro_sub": {"type": "integer", "description": "Micro-grid subdivision per cell (2..8, default 5)."},
                "classify_icons": {"type": "boolean", "default": True},
                "max_icons": {"type": "integer", "default": 30},
                "min_icon_prob": {"type": "number", "default": 0.28},
                "include_embeddings": {"type": "boolean", "default": False},
                "include_grid_tensor": {"type": "boolean", "default": False},
                "save_screenshot": {"type": "string"},
            },
        },
    },
    {
        "name": "cua_apps",
        "description": "List running GUI apps and visible on-screen windows.",
        "inputSchema": {"type": "object", "properties": {"filter": {"type": "string"}}},
    },
    {
        "name": "cua_focus",
        "description": "Focus (or launch) a macOS app by name or bundle ID.",
        "inputSchema": {
            "type": "object",
            "required": ["app"],
            "properties": {"app": {"type": "string"}, "launch": {"type": "boolean", "default": False}},
        },
    },
    {
        "name": "cua_click",
        "description": "Click an @uN ref, symbolic grid cell ('J5' or micro-cell 'J5.13', optional continuous cell_dx/cell_dy in 0..1), or logical (x, y). Supports left/right/middle, multi-click, modifiers, and smooth Bezier motion.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string"}, "cell": {"type": "string"},
                "cell_dx": {"type": "number"}, "cell_dy": {"type": "number"},
                "x": {"type": "number"}, "y": {"type": "number"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "clicks": {"type": "integer", "default": 1},
                "modifiers": {"type": "array", "items": {"type": "string"}},
                "use_ax": {"type": "boolean", "default": True},
                "smooth": {"type": "boolean", "default": False},
                "duration_ms": {"type": "integer", "default": 150},
            },
        },
    },
    {
        "name": "cua_move",
        "description": "Move mouse cursor to @uN ref, cell (optional cell_dx/cell_dy), or (x, y), instant or smooth Bezier.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string"}, "cell": {"type": "string"},
                "cell_dx": {"type": "number"}, "cell_dy": {"type": "number"},
                "x": {"type": "number"}, "y": {"type": "number"},
                "smooth": {"type": "boolean", "default": False}, "duration_ms": {"type": "integer", "default": 180},
            },
        },
    },
    {
        "name": "cua_mouse_hold",
        "description": "Press and hold ('down') or release ('up') a mouse button at ref/cell/(x,y) or current cursor.",
        "inputSchema": {
            "type": "object",
            "required": ["state"],
            "properties": {
                "state": {"type": "string", "enum": ["down", "up"]},
                "ref": {"type": "string"}, "cell": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
            },
        },
    },
    {
        "name": "cua_drag",
        "description": "Drag from from_ref/from_cell/(x1,y1) to to_ref/to_cell/(x2,y2).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "from_ref": {"type": "string"}, "to_ref": {"type": "string"},
                "from_cell": {"type": "string"}, "to_cell": {"type": "string"},
                "x1": {"type": "number"}, "y1": {"type": "number"},
                "x2": {"type": "number"}, "y2": {"type": "number"},
                "button": {"type": "string", "enum": ["left", "right"], "default": "left"},
                "steps": {"type": "integer", "default": 16}, "duration_ms": {"type": "integer", "default": 200},
                "verify": {"type": "boolean", "default": False, "description": "Post-action screen-delta proof the drop landed"},
            },
        },
    },
    {
        "name": "cua_scroll",
        "description": "Scroll vertically/horizontally (line or pixel units) at ref/cell/(x,y) or current cursor.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string"}, "cell": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"},
                "dx": {"type": "integer", "default": 0}, "dy": {"type": "integer", "default": -5},
                "unit": {"type": "string", "enum": ["line", "pixel"], "default": "line"},
                "verify": {"type": "boolean", "default": False, "description": "Post-action screen-delta proof the scroll moved content"},
            },
        },
    },
    {
        "name": "cua_type",
        "description": "Type text live (hardware keycodes + Unicode fallback) into @uN ref, cell, or current focus.",
        "inputSchema": {
            "type": "object",
            "required": ["text"],
            "properties": {
                "text": {"type": "string"}, "ref": {"type": "string"}, "cell": {"type": "string"},
                "clear": {"type": "boolean", "default": False},
                "press_enter": {"type": "boolean", "default": False},
                "delay_ms": {"type": "integer", "default": 6},
                "jitter_ms": {"type": "integer", "default": 0},
                "use_ax": {"type": "boolean", "default": True},
                "verify": {"type": "boolean", "default": False, "description": "Post-action screen-delta proof the text landed (ax_set_value is verified by AX itself)"},
            },
        },
    },
    {
        "name": "cua_key",
        "description": "Press a key or hotkey combo (e.g. 'cmd+c', 'cmd+shift+p', 'return', 'escape'), or hold ('down'/'up').",
        "inputSchema": {
            "type": "object",
            "required": ["combo"],
            "properties": {
                "combo": {"type": "string"},
                "state": {"type": "string", "enum": ["press", "down", "up"], "default": "press"},
                "verify": {"type": "boolean", "default": False, "description": "Post-action screen-delta proof the keypress had a visible effect"},
            },
        },
    },
    {
        "name": "cua_clipboard",
        "description": "Read or write the macOS clipboard.",
        "inputSchema": {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": ["get", "set"], "default": "get"}, "text": {"type": "string"}},
        },
    },
    {
        "name": "cua_wait_for_change",
        "description": "Wait until the screen's SigLIP2 semantic state changes by min_delta (faster and smarter than fixed sleep).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeout_ms": {"type": "integer", "default": 4000},
                "poll_ms": {"type": "integer", "default": 80},
                "min_delta": {"type": "number", "default": 0.015},
                "app": {"type": "string"},
            },
        },
    },
    {
        "name": "cua_wait_for",
        "description": "Event-driven wait on a condition: polls a fast observe until refs/text/app match (e.g. ref_gone='u12' waits for a dialog to close, text='Done' waits for a label to appear).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeout_ms": {"type": "integer", "default": 8000},
                "poll_ms": {"type": "integer", "default": 150},
                "ref_gone": {"type": "string"},
                "ref_present": {"type": "string"},
                "text": {"type": "string"},
                "text_gone": {"type": "string"},
                "app": {"type": "string"},
            },
        },
    },
    {
        "name": "cua_screenshot",
        "description": "Capture a PNG screenshot of the screen or a specific app window.",
        "inputSchema": {
            "type": "object",
            "properties": {"app": {"type": "string"}, "window_id": {"type": "integer"}},
        },
    },
    {
        "name": "cua_clear_cache",
        "description": "Clear the daemon's cached screen crops/tiles and state baseline — use when captures seem stale.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cua_cancel",
        "description": "Cooperatively abort in-flight long ops (waits, batches, types, drags). Ops started after this call are unaffected — unlike the kill switch it does not latch.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cua_task_status",
        "description": "Poll an async cua_task job: returns running/finished/error plus the full pilot result when done.",
        "inputSchema": {
            "type": "object",
            "required": ["job_id"],
            "properties": {"job_id": {"type": "string"}},
        },
    },
    {
        "name": "cua_task_cancel",
        "description": "Cancel a running async cua_task job by tripping the hardware kill switch (the pilot aborts at its next step).",
        "inputSchema": {
            "type": "object",
            "required": ["job_id"],
            "properties": {"job_id": {"type": "string"}},
        },
    },
    {
        "name": "cua_batch",
        "description": "Execute a speculative sequence of actions (click, type, key, drag, scroll, sleep, assert_app, wait_for_change) in a single round-trip. Aborts automatically on kill switch or human mouse override.",
        "inputSchema": {
            "type": "object",
            "required": ["actions"],
            "properties": {
                "actions": {"type": "array", "items": {"type": "object"}},
                "stop_on_error": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "cua_kill_switch",
        "description": "Inspect, trigger ('trip'), or clear ('reset') the OS-level hardware kill switch (global hotkey: Ctrl+Opt+Cmd+Esc).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["status", "trip", "reset"], "default": "status"},
                "reason": {"type": "string"},
            },
        },
    },
    {
        "name": "cua_click_and_verify",
        "description": "Click an @uN ref, symbolic grid cell, or (x, y) and verify visual state_delta > expect_delta; automatically escalates to native-4K 5x5 micro-zoom + hardware CGEvent retry if the screen did not change.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string"}, "cell": {"type": "string"},
                "cell_dx": {"type": "number"}, "cell_dy": {"type": "number"},
                "x": {"type": "number"}, "y": {"type": "number"},
                "expect_delta": {"type": "number", "default": 0.008},
                "settle_ms": {"type": "integer", "default": 220},
                "retry_micro_zoom": {"type": "boolean", "default": True},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "use_ax": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "cua_teach_icon",
        "description": "Teach a custom third-party/web app icon in 10ms by saving its SigLIP2 visual prototype from an @uN ref, grid cell, or (x, y), or list/delete taught icons.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["teach", "list", "delete"], "default": "teach"},
                "label": {"type": "string"}, "id": {"type": "string"},
                "ref": {"type": "string"}, "cell": {"type": "string"},
                "x": {"type": "number"}, "y": {"type": "number"}, "size": {"type": "number", "default": 40},
            },
        },
    },
    {
        "name": "cua_task",
        "description": (
            "Hand the resident pilot a natural-language goal ('open Calculator and compute (84+16)*7, copy the result'). "
            "It runs an observe->plan->act->verify loop with plan tracking, stuck detection + recovery coaching, and a "
            "strict completion verifier. Returns ok, stop_reason, steps, summary, plan and the full action trace."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["goal"],
            "properties": {
                "goal": {"type": "string"},
                "provider": {"type": "string", "default": "auto"},
                "model": {"type": "string"},
                "mode": {"type": "string", "enum": ["fast", "tiled", "accurate", "dense"], "default": "fast"},
                "max_steps": {"type": "integer", "default": 50},
                "timeout_s": {"type": "number", "default": 900, "description": "Wall-clock budget in seconds (0 = unlimited)."},
                "vision": {"type": "boolean", "default": False},
                "no_verify": {"type": "boolean", "default": False},
                "no_reflect": {"type": "boolean", "default": False},
                "status_file": {"type": "string", "description": "Optional path for live JSON status while the task runs."},
                "trace_file": {"type": "string", "description": "Optional path to persist the full result incl. every step's trace."},
                "record_dir": {"type": "string", "description": "Optional dir to record the run as an MLX training episode (steps.jsonl + meta.json)."},
                "record": {"type": "boolean", "default": False, "description": "Auto-record into ~/.mac-cua/datasets/<ts>-<slug> so the run feeds the default training corpus."},
                "async": {"type": "boolean", "default": False, "description": "Return a job_id immediately instead of blocking — poll with cua_task_status, cancel with cua_task_cancel."},
            },
        },
    },
    {
        "name": "cua_record",
        "description": "Control the passive CGEventTap Shadow Demonstration Recorder for MLX behavioral cloning datasets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["status", "start", "stop", "list"], "default": "status"},
                "task": {"type": "string", "description": "Task name when action='start'."},
                "include_images": {"type": "boolean", "default": False},
            },
        },
    },
]

_task_lock = threading.Lock()

# Async pilot jobs: cua_task with async=true returns a job_id immediately;
# cua_task_status polls it, cua_task_cancel trips the kill switch for it.
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_job_seq = [0]


TOOL_TO_RPC = {
    "cua_status": "status",
    "cua_observe": "observe",
    "cua_apps": "apps",
    "cua_focus": "focus",
    "cua_click": "click",
    "cua_click_and_verify": "click_and_verify",
    "cua_move": "move",
    "cua_drag": "drag",
    "cua_scroll": "scroll",
    "cua_type": "type",
    "cua_clipboard": "clipboard",
    "cua_wait_for_change": "wait_for_change",
    "cua_wait_for": "wait_for",
    "cua_batch": "batch",
    "cua_screenshot": "screenshot",
    "cua_clear_cache": "clear_cache",
    "cua_cancel": "cancel",
}


def dispatch(name: str, args: dict):
    if name == "cua_task":
        agent_dir = Path(__file__).resolve().parent.parent / "agent"
        if str(agent_dir) not in sys.path:
            sys.path.insert(0, str(agent_dir))
        from loop import run_agent_task  # noqa: E402

        # status_file/trace_file must stay inside dirs the caller is already
        # trusted to write — an arbitrary path would let the MCP caller
        # truncate/overwrite local files via the pilot's writers.
        def checked_path(key: str):
            raw = args.get(key)
            if not raw:
                return None
            p = Path(str(raw)).expanduser().resolve()
            allowed = (Path.home() / ".mac-cua").resolve(), Path(tempfile.gettempdir()).resolve()
            if not any(p == a or p.is_relative_to(a) for a in allowed):
                raise ValueError(f"{key} must be under ~/.mac-cua or the system temp dir")
            return p

        try:
            status_path = checked_path("status_file")
            trace_path = checked_path("trace_file")
            record_path = checked_path("record_dir")
            if record_path is None and args.get("record"):
                slug = re.sub(r"[^a-z0-9]+", "-", str(args.get("goal", "")).lower())[:40].strip("-") or "task"
                record_path = Path.home() / ".mac-cua" / "datasets" / f"{int(time.time())}-{slug}-{os.getpid()}"
        except ValueError as e:
            return {"error": str(e)}

        def _task_kwargs():
            return dict(
                provider=str(args.get("provider") or "auto"),
                model=args.get("model"),
                mode=str(args.get("mode") or "fast"),
                max_steps=max(1, min(200, int(args.get("max_steps", 50)))),
                time_budget_s=max(0.0, min(3600.0, float(args.get("timeout_s", 900)))),
                vision=bool(args.get("vision", False)),
                status_file=status_path,
                trace_file=trace_path,
                record_dir=record_path,
                verify_done=not args.get("no_verify", False),
                reflect=not args.get("no_reflect", False),
            )

        # Two pilots at once would fight over the shared refCache and the
        # physical cursor — each can remap the other's @uN refs mid-flight.
        # Fail fast instead of silently targeting the wrong control.
        if not _task_lock.acquire(blocking=False):
            return {"error": "a pilot task is already running; wait for it or trip the kill switch"}

        if args.get("async"):
            _job_seq[0] += 1
            job_id = f"task-{_job_seq[0]}-{int(time.time())}"
            with _jobs_lock:
                _jobs[job_id] = {"state": "running", "goal": str(args["goal"]),
                                 "started_at": time.time(), "result": None}

            def _job_run():
                try:
                    res = run_agent_task(str(args["goal"]), **_task_kwargs())
                    with _jobs_lock:
                        _jobs[job_id]["state"] = "finished"
                        _jobs[job_id]["result"] = res
                except Exception as e:
                    with _jobs_lock:
                        _jobs[job_id]["state"] = "error"
                        _jobs[job_id]["result"] = {"ok": False, "error": str(e)}
                finally:
                    _task_lock.release()

            t = threading.Thread(target=_job_run, daemon=True)
            _task_threads.append(t)
            t.start()
            return {"ok": True, "job_id": job_id, "async": True,
                    "poll": f"cua_task_status job_id={job_id}"}

        try:
            return run_agent_task(str(args["goal"]), **_task_kwargs())
        finally:
            _task_lock.release()
    if name == "cua_task_status":
        job_id = str(args.get("job_id") or "")
        with _jobs_lock:
            job = _jobs.get(job_id)
        if not job:
            return {"ok": False, "error": f"unknown job_id '{job_id}'"}
        out = {"ok": True, "job_id": job_id, "state": job["state"],
               "goal": job["goal"], "elapsed_s": round(time.time() - job["started_at"], 1)}
        if job["state"] != "running":
            out["result"] = job["result"]
        return out
    if name == "cua_task_cancel":
        job_id = str(args.get("job_id") or "")
        with _jobs_lock:
            job = _jobs.get(job_id)
        if not job:
            return {"ok": False, "error": f"unknown job_id '{job_id}'"}
        if job["state"] != "running":
            return {"ok": True, "job_id": job_id, "state": job["state"], "note": "already finished"}
        # The pilot checks the kill switch between every step — tripping it is
        # the cancellation path (the job lands state=finished, ok:false).
        ks = _client().rpc("trigger_kill_switch", {"reason": f"MCP cancel of {job_id}"})
        return {"ok": True, "job_id": job_id, "cancel_sent": True, "kill_switch": ks}
    if name == "cua_teach_icon":
        act = args.get("action", "teach")
        if act == "list":
            return _client().rpc("list_custom_icons")
        if act == "delete":
            return _client().rpc("delete_custom_icon", {k: v for k, v in args.items() if k in ("id", "label")})
        return _client().rpc("teach_icon", {k: v for k, v in args.items() if k != "action"})
    if name == "cua_record":
        act = args.get("action", "status")
        if act == "start":
            return _client().rpc("record_start", {"task": args.get("task", "demo"), "include_images": bool(args.get("include_images", False))})
        if act == "stop":
            return _client().rpc("record_stop")
        if act == "list":
            return _client().rpc("record_list")
        return _client().rpc("record_status")
    if name == "cua_kill_switch":
        act = args.get("action", "status")
        if act == "trip":
            return _client().rpc("trigger_kill_switch", {"reason": args.get("reason", "MCP trigger")})
        if act == "reset":
            return _client().rpc("reset_kill_switch")
        return _client().rpc("status").get("kill_switch", {})
    if name == "cua_mouse_hold":
        method = "mouse_down" if args.get("state") == "down" else "mouse_up"
        return _client().rpc(method, {k: v for k, v in args.items() if k != "state"})
    if name == "cua_key":
        st = args.get("state", "press")
        if st in ("down", "up"):
            # key_down/key_up take a single key name + modifier list — a
            # combo string like "cmd+c" is not a valid key. Split it so
            # held-modifier workflows (hold shift, press keys) work.
            parts = [p for p in str(args["combo"]).split("+") if p]
            key = parts[-1] if parts else args["combo"]
            return _client().rpc(f"key_{st}", {"key": key, "modifiers": parts[:-1]})
        return _client().rpc("key", {k: v for k, v in args.items() if k != "state"})
    if name in TOOL_TO_RPC:
        return _client().rpc(TOOL_TO_RPC[name], args)
    raise RuntimeError(f"Unknown tool: {name}")


_reply_lock = threading.Lock()


def reply(mid, result=None, error=None):
    out = {"jsonrpc": "2.0", "id": mid}
    if error is not None:
        out["error"] = {"code": -32603, "message": str(error)}
    else:
        out["result"] = result
    with _reply_lock:
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


_task_threads: list[threading.Thread] = []


def _call_tool(mid, params):
    try:
        res = dispatch(params.get("name", ""), params.get("arguments") or {})
        # A tool that ran but failed (ok:false — e.g. a pilot task that hit a
        # daemon error, timed out, or stopped by the kill switch) must still
        # flag isError so clients don't read it as a successful call.
        reply(mid, {"isError": isinstance(res, dict) and res.get("ok") is False,
                    "content": [{"type": "text", "text": json.dumps(res, indent=2)}]})
    except Exception as exc:
        reply(mid, {"isError": True, "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}]})


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if not isinstance(params, dict):
            # JSON-RPC permits array params; without this, .get() below would
            # raise outside the handler and kill the whole server mid-task.
            params = {}
        if method == "initialize":
            reply(mid, {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mac-cua", "version": "1.3.0"},
            })
        elif method in ("initialized", "notifications/initialized"):
            pass
        elif method == "ping":
            reply(mid, {})
        elif method == "tools/list":
            reply(mid, {"tools": TOOLS})
        elif method == "tools/call":
            if params.get("name") == "cua_task":
                # Run the (long) pilot task off the read loop so other calls —
                # especially cua_kill_switch trip — are still serviced while a
                # task is running. JSON-RPC replies need not preserve order.
                t = threading.Thread(target=_call_tool, args=(mid, params), daemon=True)
                _task_threads.append(t)
                t.start()
            else:
                _call_tool(mid, params)
        elif mid is not None:
            reply(mid, error=f"unknown method {method}")
    # stdin EOF ends the read loop — don't drop a running pilot task; its
    # reply would otherwise be lost with the daemon thread.
    for t in _task_threads:
        t.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

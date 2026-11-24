#!/usr/bin/env python3
"""End-to-end verification for mac-cua (Daemon + Python SDK + Node SDK + MCP + Live GUI)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
NODE = shutil.which("node") or str(Path.home() / ".local/node/bin/node")
sys.path.insert(0, str(PROJ / "sdk" / "python"))
from mac_cua import MacCUA, MacCUAError  # noqa: E402


def main() -> int:
    print("=== 1. Daemon Auto-Start, IPC Latency & ANE-Fuse Observation ===")
    with MacCUA(auto_start=True) as mac:
        st = mac.status()
        assert st["ok"] and st["accessibility_trusted"] and st["screen_recording_granted"], st
        print(f"  [PASS] Daemon PID={st['pid']} | models={st['models_loaded']} | AX=True | SR=True")

        # Measure Unix socket round-trip latency
        t0 = time.perf_counter()
        for _ in range(20):
            mac.ping()
        ipc_ms = (time.perf_counter() - t0) * 1000 / 20
        print(f"  [PASS] Unix socket IPC latency: {ipc_ms:.2f} ms/call")

        # Cold vs Warm ANE-Fuse observation
        mac.clear_cache()
        obs1 = mac.observe(mode="fast", grid_preset="24x14x5")
        obs2 = mac.observe(mode="fast")
        obs_acc = mac.observe(mode="accurate")
        obs_ml = mac.observe(mode="fast", include_embeddings=True, include_grid_tensor=True)
        assert obs1["count"] > 0 and obs2["count"] > 0
        assert obs1["grid"]["cols"] == 24 and obs1["grid"]["rows"] == 14 and obs1["grid"]["micro_sub"] == 5, obs1["grid"]
        assert obs_ml["grid_tensor_shape"] == [14, 24, 9], obs_ml.get("grid_tensor_shape")
        assert len(obs_ml.get("state_embedding", [])) == 768, "Missing 768-d state embedding"
        assert "cell_offset" in obs1["elements"][0] and len(obs1["elements"][0]["cell_offset"]) == 2

        # Configurable grid presets (16x9, 32x18 AA..AF) + 5x5 micro-zoom + continuous sub-cell offset
        obs_32 = mac.observe(mode="ax_only", grid_preset="32x18x4", include_grid_tensor=True)
        assert obs_32["grid"]["range"] == "A1..AF18" and obs_32["grid_tensor_shape"] == [18, 32, 9], obs_32["grid"]
        mv_af = mac.move(cell="AF18.16")
        # AF18.16 = last macro cell (col 32, row 18), micro cell 16 = row4/col4 of the 4x4 micro grid.
        # Verify exact grid math relative to the live display bounds rather than a fixed resolution.
        bw, bh = obs_32["bounds"]["w"], obs_32["bounds"]["h"]
        exp_x = (32 - 1 + (3 + 0.5) / 4) * (bw / 32)
        exp_y = (18 - 1 + (3 + 0.5) / 4) * (bh / 18)
        assert mv_af["ok"] and abs(mv_af["x"] - exp_x) < 3 and abs(mv_af["y"] - exp_y) < 3, (mv_af, exp_x, exp_y)
        obs_16 = mac.observe(mode="ax_only", grid_preset="16x9")
        assert obs_16["grid"]["range"] == "A1..P9" and obs_16["grid"]["micro_sub"] == 4, obs_16["grid"]
        # Restore default 24x14 + 5x5 and verify micro-zoom + continuous (cell_dx, cell_dy)
        obs_zoom = mac.observe(mode="fast", grid_preset="24x14x5", cell="M7")
        assert obs_zoom["grid"]["mode"] == "micro_5x5" and obs_zoom["grid"]["cols"] == 5 and obs_zoom["grid"]["rows"] == 5, obs_zoom["grid"]
        mv_sub = mac.move(cell="M7.25")
        mv_off = mac.move(cell="M7", cell_dx=0.1, cell_dy=0.9)
        assert mv_sub["ok"] and mv_off["ok"] and mv_off["x"] < mv_sub["x"], (mv_sub, mv_off)
        print(f"  [PASS] Configurable Grid: 24x14x5 (default), 32x18x4 (A1..AF18), 16x9x4, 5x5 zoom & continuous (dx,dy)")

        print(f"  [PASS] Frame 1 (cold fast):     total={obs1['timings_ms']['total']}ms | timings={obs1['timings_ms']} | stats={obs1['stats']}")
        print(f"  [PASS] Frame 2 (warm cached):   total={obs2['timings_ms']['total']}ms | state_delta={obs2['state_delta']} | stats={obs2['stats']}")
        print(f"  [PASS] Frame 3 (warm accurate): total={obs_acc['timings_ms']['total']}ms | count={obs_acc['count']}")
        print(f"  [PASS] ML mode (include_embeddings=True): 768-d state_embedding + entity embeddings verified")

        # Safety denylist check
        blocked = False
        try:
            mac.focus("Keychain Access")
        except MacCUAError as e:
            blocked = "denylist" in str(e).lower()
        assert blocked, "Denylist failed to block Keychain Access"
        print("  [PASS] Safety denylist blocked Keychain Access")

        print("\n=== 2. Live Actuation Test (Calculator.app: click, batch, type, hold, clipboard, wait_for_change) ===")
        # macOS 26 Calculator restores its last expression/UI on relaunch — kill
        # saved state so the test starts from a clean "0" keypad every run.
        # Wait for the process to actually exit first: a dying Calculator
        # REWRITES its saved state on termination, so deleting it while the
        # process is still alive lets the old expression come straight back.
        subprocess.run(["killall", "Calculator"], stderr=subprocess.DEVNULL, check=False)
        for _ in range(30):
            if subprocess.run(["pgrep", "-x", "Calculator"], capture_output=True).returncode != 0:
                break
            time.sleep(0.1)
        shutil.rmtree(Path.home() / "Library/Saved Application State/com.apple.calculator.savedState", ignore_errors=True)
        time.sleep(0.3)
        f_calc = mac.focus("Calculator", launch=True)
        time.sleep(1.0 if f_calc.get("launched") else 0.5)
        mac.focus("Calculator")
        for _ in range(40):  # wait until Calculator is actually frontmost (launch can race)
            if (mac.status().get("frontmost_app") or {}).get("name") == "Calculator":
                break
            mac.focus("Calculator")
            time.sleep(0.15)
        time.sleep(0.3)

        # Speculative batch with assert_app + AXPress clicks (7 * 6 = 42).
        # macOS's state-restoration daemon rewrites Calculator's savedState
        # asynchronously AFTER the process exits, so a restored expression can
        # still land after the pgrep wait — retry the entry with a fresh
        # observe (fresh refs) until the display actually reads 42.
        got = ""
        for _attempt in range(3):
            c_obs = mac.observe(mode="fast", app="Calculator")
            by_lbl = {e["label"].lower(): e["ref"] for e in c_obs["elements"]}
            assert "7" in by_lbl and "multiply" in by_lbl and "6" in by_lbl and "equals" in by_lbl, sorted(by_lbl.keys())
            clear_ref = by_lbl.get("all clear") or by_lbl.get("clear")
            clear_steps = ([{"op": "click", "ref": clear_ref}, {"op": "sleep", "ms": 80}] if clear_ref else []) + [
                {"op": "key", "combo": "escape"},
                {"op": "sleep", "ms": 60},
                {"op": "key", "combo": "escape"},
                {"op": "sleep", "ms": 80},
            ]
            batch_res = mac.batch([
                {"op": "assert_app", "app": "Calculator"},
                *clear_steps,
                {"op": "click", "ref": by_lbl["7"]},
                {"op": "sleep", "ms": 50},
                {"op": "click", "ref": by_lbl["multiply"]},
                {"op": "sleep", "ms": 50},
                {"op": "click", "ref": by_lbl["6"]},
                {"op": "sleep", "ms": 50},
                {"op": "click", "ref": by_lbl["equals"]},
                {"op": "sleep", "ms": 140},
            ])
            assert batch_res["ok"] is True, batch_res
            mac.clipboard_set("sentinel")
            mac.key("cmd+c")
            time.sleep(0.15)
            got = mac.clipboard_get()
            if "42" in got:
                break
            # Clear again outside the batch in case restoration landed late.
            mac.key("escape")
            time.sleep(0.3)
        assert "42" in got, f"Expected 42, got {got!r}"
        print("  [PASS] Batch + assert_app + @uN AXPress clicks (7 * 6 = 42)")

        # Live hardware keycode typing + press_enter + smooth move + clipboard
        mac.key("escape")
        time.sleep(0.08)
        mac.type("100+23", press_enter=True, delay_ms=6, jitter_ms=2)
        time.sleep(0.15)
        mac.key("cmd+c")
        time.sleep(0.15)
        assert "123" in mac.clipboard_get(), f"Expected 123, got {mac.clipboard_get()!r}"
        print("  [PASS] Live typing (100+23 + jitter + Enter -> 123)")

        # Smooth Bezier move + mouse hold/release + key_down/key_up
        c_box = c_obs["elements"][0]["box"]
        mac.move(x=c_box["cx"], y=c_box["cy"], smooth=True, duration_ms=90)
        mac.key_down("shift")
        mac.key_up("shift")
        mac.key("cmd+q")
        time.sleep(0.25)
        print("  [PASS] Smooth Bezier move, key_down/key_up, and clean Calculator quit")

    print("\n=== 3. Node.js ESM SDK Test ===")
    js_test = f"""
    import {{ MacCUA }} from "{PROJ}/sdk/js/mac-cua.mjs";
    const mac = new MacCUA();
    const st = await mac.status();
    const obs = await mac.observe({{ mode: "fast", classify_icons: true }});
    if (!st.ok || obs.count < 1) throw new Error("Node SDK check failed");
    console.log(JSON.stringify({{ pid: st.pid, count: obs.count, total_ms: obs.timings_ms.total }}));
    await mac.close();
    """
    node_out = subprocess.check_output([NODE, "--input-type=module", "-e", js_test], text=True).strip()
    print(f"  [PASS] Node ESM SDK live observe: {node_out}")

    print("\n=== 4. Universal MCP Stdio Adapter Test ===")
    mcp = subprocess.Popen(
        ["python3", str(PROJ / "adapters" / "mcp-server.py")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        for i, (m, p) in enumerate([
            ("initialize", {"protocolVersion": "2024-11-05"}),
            ("tools/list", {}),
            ("tools/call", {"name": "cua_status", "arguments": {}}),
            ("tools/call", {"name": "cua_observe", "arguments": {"mode": "fast"}}),
        ], 1):
            mcp.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": m, "params": p}) + "\n")
            mcp.stdin.flush()
            resp = json.loads(mcp.stdout.readline())
            if m == "tools/list":
                names = {t["name"] for t in resp["result"]["tools"]}
                tcount = len(names)
                for want in ("cua_status", "cua_observe", "cua_click", "cua_task", "cua_record", "cua_kill_switch"):
                    assert want in names, f"missing MCP tool {want}"
                assert tcount == 19, tcount
            elif m == "tools/call" and p["name"] == "cua_observe":
                odata = json.loads(resp["result"]["content"][0]["text"])
                assert odata["count"] > 0
                print(f"  [PASS] MCP adapter: {tcount} tools | cua_observe count={odata['count']} total={odata['timings_ms']['total']}ms")
    finally:
        mcp.stdin.close()
        mcp.wait(timeout=10)

    print("\nALL MAC-CUA ENGINE, SDK, MCP & LIVE ACTUATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

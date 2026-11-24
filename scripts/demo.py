#!/usr/bin/env python3
"""mac-cua demo — watch the engine drive Calculator by itself.

Observe -> target buttons by label -> click_and_verify -> read the result.
No LLM needed: proves perception + actuation end-to-end in ~10s.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sdk" / "python"))
from mac_cua import MacCUA  # noqa: E402

SEQUENCE = ["Clear", "4", "2", "Multiply", "8", "Equals"]  # 42 * 8 = 336
EXPECTED = "336"


def find_button(elements, label: str):
    cand = [e for e in elements
            if (e.get("label") or "").strip() == label
            and e.get("source") in ("ax", "fused")]
    if not cand:  # fall back to OCR/icon matches
        cand = [e for e in elements if (e.get("label") or "").strip() == label]
    return min(cand, key=lambda e: (e.get("box") or {}).get("w", 9999) * (e.get("box") or {}).get("h", 9999), default=None)


def main() -> int:
    print("mac-cua demo: driving Calculator — 42 × 8")
    mac = MacCUA(auto_start=True)
    try:
        st = mac.status()
        print(f"  daemon pid={st.get('pid')}  models={st.get('models') or st.get('mode') or 'ax+ocr'}")

        print("  focusing Calculator…")
        mac.focus("Calculator", launch=True)
        time.sleep(1.2)
        mac.rpc("key", {"combo": "cmd+1"})  # basic mode, deterministic layout
        time.sleep(0.4)

        t0 = time.time()
        obs = mac.observe(mode="fast")
        dt = (time.time() - t0) * 1000
        elements = obs.get("elements") or []
        print(f"  observe: {len(elements)} elements in {dt:.0f}ms")

        for i, label in enumerate(SEQUENCE):
            if i == 0:  # keep re-observing until the Clear button shows — Calculator may still be settling
                for _ in range(10):
                    if find_button(elements, "Clear") or find_button(elements, "All Clear"):
                        break
                    time.sleep(0.4)
                    elements = (mac.observe(mode="fast") or {}).get("elements") or []
            ent = find_button(elements, label) or (find_button(elements, "All Clear") if label == "Clear" else None)
            if not ent:
                print(f"  !! could not find '{label}' button — aborting")
                return 1
            tgt = {"ref": ent["ref"], "settle_ms": 260}
            if 0 < i < len(SEQUENCE) - 1:
                tgt["expect_delta"] = 0.003
            res = mac.rpc("click_and_verify", tgt)
            point = res.get("x"), res.get("y")
            print(f"  click '{label}'  ref={ent['ref']} -> ({point[0]}, {point[1]})  verified={bool(res.get('verified', res.get('ok')))}")
            time.sleep(0.25)
            obs = mac.observe(mode="fast")
            elements = obs.get("elements") or []

        # Read the display: the result is the AXStaticText whose label is a
        # bare number (Calculator prefixes it with a LTR mark — \u200e — so
        # strip non-digit formatting before comparing).
        result = None
        for e in elements:
            lbl = (e.get("label") or "")
            if any(op in lbl for op in ("×", "÷", "+", "−", "=")):
                continue  # the running expression, not the result
            digits = "".join(c for c in lbl if c.isdigit() or c in ".-")
            if digits and digits.lstrip("-").replace(".", "", 1).isdigit() and len(digits) >= 3:
                if e.get("source") in ("ax", "fused"):
                    result = digits
                    break
                result = result or digits
        print(f"  display reads: {result}")
        ok = result == EXPECTED
        print(f"  {'✓ DEMO PASSED' if ok else '✗ expected ' + EXPECTED}")
        print(json.dumps({"ok": ok, "result": result}))
        return 0 if ok else 1
    finally:
        mac.close()


if __name__ == "__main__":
    raise SystemExit(main())

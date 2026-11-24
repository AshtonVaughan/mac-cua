#!/usr/bin/env python3
"""Pilot battery — measurable multi-step task completion for the agent loop.

Runs a fixed battery of REAL end-to-end tasks through run_agent_task with a
live provider, then reports per-task outcome and an aggregate completion rate.
Each task has a deterministic check (clipboard contents or frontmost app) so
'ok' is corroborated, not just claimed by the model.

Usage:
    python3 tests/pilot_battery.py [--provider deepseek] [--max-steps 25] [--vision]
    MAC_CUA_BATTERY_TASKS=calc_mulcopy,safari_example python3 tests/pilot_battery.py  # subset

Requires: running mac-cua daemon (auto-starts), a provider key
(DEEPSEEK_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY / ANTHROPIC_API_KEY),
and a quiescent desktop (no other app stealing focus).
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import random
import shutil
import subprocess
import tempfile
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sdk" / "python"))

from mac_cua import MacCUA  # noqa: E402
from loop import run_agent_task  # noqa: E402

CALC_STATE = Path.home() / "Library/Saved Application State/com.apple.calculator.savedState"


class BatterySkip(Exception):
    """Setup refused: the target already exists and the battery didn't create
    it — deleting a user's real file/folder to run a test is never OK."""


def _guarded_reset(paths: list[Path], marker_name: str) -> None:
    """Delete battery-created outputs, skip the task on foreign files.

    The first run drops a sibling marker file; later runs may delete the
    target only while that marker is present. A pre-existing path with no
    marker is user data — raise BatterySkip instead of destroying it.
    """
    marker = paths[0].parent / marker_name
    if any(p.exists() for p in paths) and not marker.is_file():
        raise BatterySkip(
            f"{paths[0]} already exists and wasn't created by the battery — "
            "refusing to delete it")
    for p in paths:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
    marker.touch()


def quit_app(name: str, battery_docs_ok: bool = False) -> None:
    """Reset an app for a test without ever destroying user work.

    If the app isn't running there is nothing to do (and `tell application`
    would LAUNCH it). If it has modified documents we leave it running and
    warn — silently discarding someone's unsaved edits is worse than a
    dirty test slate. With battery_docs_ok, modified docs are inspected and
    discarded ONLY when every one contains a 'battery' marker (docs this
    battery itself littered on a previous run) — anything else still wins.
    'quit saving no' then closes cleanly without a save sheet (a plain
    'quit' blocks the AppleScript forever behind the prompt).
    """
    if subprocess.run(["pgrep", "-x", name], capture_output=True).returncode != 0:
        return
    try:
        probe = subprocess.run(
            ["osascript", "-e",
             f'tell application "{name}" to count (documents whose modified is true)'],
            capture_output=True, text=True, timeout=10)
        unsaved = int((probe.stdout or "").strip() or "0")
    except (subprocess.TimeoutExpired, ValueError):
        # App has no document model (e.g. Calculator) or the AppleEvent
        # stalled — either way there are no documents to protect.
        unsaved = 0
    if unsaved:
        if battery_docs_ok and _only_battery_docs(name):
            subprocess.run(
                ["osascript", "-e",
                 f'tell application "{name}" to close (documents whose modified is true) saving no'],
                capture_output=True, timeout=15)
        else:
            print(f"  !! {name} has {unsaved} unsaved document(s) — "
                  f"leaving it running rather than discarding work", flush=True)
            return
    quit_ok = False
    for _ in range(2):
        try:
            subprocess.run(["osascript", "-e",
                            f'tell application "{name}" to quit saving no'],
                           capture_output=True, timeout=10)
            quit_ok = True
            break
        except subprocess.TimeoutExpired:
            # AppleEvents can stall while the app is mid-launch — retry once.
            time.sleep(1.5)
            continue
    if quit_ok:
        subprocess.run(["killall", name], capture_output=True)
    else:
        # The app ignored graceful quit — we can't tell whether it holds
        # unsaved edits, so leave it running rather than risk user work.
        print(f"  !! {name} did not quit cleanly — leaving it running", flush=True)


def _only_battery_docs(name: str) -> bool:
    """True only when EVERY modified document is battery litter — every
    non-empty line containing the 'battery' marker. A user doc the pilot
    typed 'battery-' into still has unmarked lines, so it stays protected."""
    try:
        probe = subprocess.run(
            ["osascript", "-e",
             f'set n to 0\n'
             f'set b to 0\n'
             f'tell application "{name}"\n'
             f'  repeat with d in (documents whose modified is true)\n'
             f'    set n to n + 1\n'
             f'    set allMarked to true\n'
             f'    set hasLine to false\n'
             f'    repeat with p in (paragraphs of (text of d))\n'
             f'      if p is not "" then\n'
             f'        set hasLine to true\n'
             f'        if p does not contain "battery" then set allMarked to false\n'
             f'      end if\n'
             f'    end repeat\n'
             f'    if allMarked and hasLine then set b to b + 1\n'
             f'  end repeat\n'
             f'end tell\n'
             f'return (n as string) & "/" & (b as string)'],
            capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        return False
    try:
        n_s, b_s = (probe.stdout or "").strip().split("/")
        n, b = int(n_s), int(b_s)
    except ValueError:
        return False
    return n > 0 and n == b


def reset_calculator() -> None:
    quit_app("Calculator")
    # A dying Calculator rewrites its saved state on termination — wait for
    # the exit before deleting it or the old expression comes straight back.
    for _ in range(30):
        if subprocess.run(["pgrep", "-x", "Calculator"], capture_output=True).returncode != 0:
            break
        time.sleep(0.1)
    subprocess.run(["rm", "-rf", str(CALC_STATE)], capture_output=True)


def check_clipboard(want: str) -> tuple[bool, str]:
    # Canonicalize: line endings, thousands separators, per-line trailing
    # spaces, and a trailing "/" on URLs — the pilot's copy is right whether
    # or not the address bar included the slash.
    norm = lambda s: "\n".join(l.rstrip() for l in
        s.replace("\r\n", "\n").replace("\r", "\n").strip().splitlines()).rstrip("/")
    got = norm(MacCUA(auto_start=True).clipboard_get()).replace(",", "")
    # Never record clipboard CONTENT — on a failed task it may be the user's
    # unrelated clipboard text, and the report is a file on disk.
    ok = got == norm(want).replace(",", "")
    return ok, f"clipboard {'matches' if ok else 'differs'} (len={len(got)}) want={want!r}"


def check_frontmost(want: str) -> tuple[bool, str]:
    got = str(MacCUA(auto_start=True).status().get("frontmost_app") or "")
    return want.lower() in got.lower(), f"frontmost={got!r} want={want!r}"


def check_dir(path: Path) -> tuple[bool, str]:
    """Deterministic filesystem check: the folder the task created exists."""
    return (True, f"{path} exists") if path.is_dir() else (False, f"missing dir {path}")


def check_file_any(paths: list[Path], want: str) -> tuple[bool, str]:
    """The file the task saved exists (any plausible name/extension) and
    contains the expected text — an .rtf save still carries it literally."""
    for p in paths:
        try:
            if p.exists() and want in p.read_text(errors="replace"):
                return True, f"{p.name} ok"
        except OSError:
            continue
    return False, f"none of {[p.name for p in paths]} contains {want!r}"


TASKS: list[dict] = [
    {
        "id": "calc_mulcopy",
        "goal": "Open Calculator and compute (84+16)*7, then copy the result to the clipboard",
        "setup": reset_calculator,
        "check": lambda: check_clipboard("700"),
    },
    {
        "id": "calc_simple",
        "goal": "Open Calculator and compute 12*8, then copy the result to the clipboard",
        "setup": reset_calculator,
        "check": lambda: check_clipboard("96"),
    },
    {
        "id": "textedit_write",
        "goal": "Open TextEdit, create a new document, type 'battery-check-42', then copy that exact text to the clipboard",
        "setup": lambda: quit_app("TextEdit", battery_docs_ok=True),
        "check": lambda: check_clipboard("battery-check-42"),
    },
    {
        "id": "cross_app_carry",
        # 'battery-' marker prefix: every TextEdit doc the battery writes
        # carries it, so quit_app(battery_docs_ok=True) can clean litter.
        "goal": ("Open Calculator and compute 25*4. Then open TextEdit, type 'battery-result: ', "
                 "paste the computed value after it, then select the whole line and copy it "
                 "to the clipboard"),
        "setup": lambda: (reset_calculator(), quit_app("TextEdit", battery_docs_ok=True)),
        "check": lambda: check_clipboard("battery-result: 100"),
    },
    {
        "id": "safari_example",
        "goal": "Open Safari and navigate to https://example.com",
        "setup": lambda: None,
        "check": lambda: check_frontmost("Safari"),
    },
    # --- broader app coverage: these also generate varied training episodes ---
    {
        # Randomized expression: each run is a different arithmetic instance,
        # so episodes don't just memorize one task — and the check is still
        # deterministic because we compute the expected value ourselves.
        "id": "calc_random",
        "instantiate": lambda: _calc_random(),
    },
    {
        "id": "calc_div",
        "goal": "Open Calculator and compute 144/12, then copy the result to the clipboard",
        "setup": reset_calculator,
        "check": lambda: check_clipboard("12"),
    },
    {
        "id": "calc_chain",
        "goal": "Open Calculator and compute (2*3+4)*5, then copy the result to the clipboard",
        "setup": reset_calculator,
        "check": lambda: check_clipboard("50"),
    },
    {
        "id": "textedit_lines",
        "goal": ("Open TextEdit, create a new document, type 'battery-alpha', press Return, "
                 "type 'battery-beta', then select all and copy the text to the clipboard"),
        "setup": lambda: quit_app("TextEdit", battery_docs_ok=True),
        "check": lambda: check_clipboard("battery-alpha\nbattery-beta"),
    },
    {
        "id": "notes_write",
        "goal": ("Open Notes, create a new note, type 'battery-note-7', "
                 "then select all and copy the text to the clipboard"),
        "setup": lambda: quit_app("Notes"),
        "check": lambda: check_clipboard("battery-note-7"),
    },
    {
        "id": "cross_app_notes",
        "goal": ("Open Calculator and compute 33*3. Then open Notes, create a new note, "
                 "type 'Total: ', paste the computed value after it, then select all and "
                 "copy the note text to the clipboard"),
        "setup": lambda: (reset_calculator(), quit_app("Notes")),
        "check": lambda: check_clipboard("Total: 99"),
    },
    {
        "id": "safari_urlcopy",
        "goal": ("Open Safari and navigate to https://example.org, then copy the page "
                 "URL to the clipboard"),
        "setup": lambda: None,
        "check": lambda: check_clipboard("https://example.org/"),
    },
    {
        "id": "reminders_open",
        "goal": "Open Reminders and create a new reminder named 'battery-rem-3'",
        "setup": lambda: quit_app("Reminders"),
        "check": lambda: check_frontmost("Reminders"),
    },
    {
        "id": "settings_open",
        "goal": "Open System Settings",
        "setup": lambda: None,
        "check": lambda: check_frontmost("System Settings"),
    },
    {
        "id": "finder_documents",
        "goal": "Open a Finder window showing the Documents folder",
        "setup": lambda: None,
        "check": lambda: check_frontmost("Finder"),
    },
    {
        "id": "music_open",
        "goal": "Open the Music app",
        "setup": lambda: None,
        "check": lambda: check_frontmost("Music"),
    },
    # --- frontier tier: multi-phase, cross-app, filesystem-verified ---
    {
        "id": "finder_new_folder",
        "goal": ("Open Finder, show the Desktop folder, and create a new folder "
                 "named 'battery-dir-9'"),
        "setup": lambda: _guarded_reset([Path.home() / "Desktop" / "battery-dir-9"],
                                      "battery-dir-9.mac-cua-battery"),
        "check": lambda: check_dir(Path.home() / "Desktop" / "battery-dir-9"),
    },
    {
        "id": "textedit_save_file",
        "goal": ("Open TextEdit, create a new document, type 'battery-saved-55', "
                 "then save the document as 'battery-saved-55' in ~/Documents"),
        "setup": lambda: (_guarded_reset([Path.home() / "Documents" / "battery-saved-55.txt",
                                        Path.home() / "Documents" / "battery-saved-55.rtf"],
                                       "battery-saved-55.mac-cua-battery"),
                          quit_app("TextEdit", battery_docs_ok=True)),
        "check": lambda: check_file_any(
            [Path.home() / "Documents" / "battery-saved-55.txt",
             Path.home() / "Documents" / "battery-saved-55.rtf"],
            "battery-saved-55"),
    },
    {
        "id": "notes_multiline",
        "goal": ("Open Notes, create a new note, type 'battery-n1', press Return, "
                 "type 'battery-n2', then select all and copy the text to the clipboard"),
        "setup": lambda: quit_app("Notes"),
        "check": lambda: check_clipboard("battery-n1\nbattery-n2"),
    },
    {
        "id": "carry_then_edit",
        "goal": ("Open Calculator and compute 18*3. Then open TextEdit, create a new "
                 "document, type 'battery-carry: ', paste the computed value, type ' DONE' "
                 "after it, then select all and copy the whole line to the clipboard"),
        "setup": lambda: (reset_calculator(), quit_app("TextEdit", battery_docs_ok=True)),
        "check": lambda: check_clipboard("battery-carry: 54 DONE"),
    },
    {
        # The long-horizon composite: 4 apps and ~30 ordered steps — the closest
        # battery task to real autonomy, with a deterministic end state.
        "id": "frontier_marathon",
        "goal": ("Do all of these in order: (1) Open Calculator and compute 7*8; "
                 "(2) Open TextEdit, create a new document, type 'battery-m: ' and paste "
                 "the computed value after it; (3) select all and copy the line to the "
                 "clipboard; (4) open Notes and create a new note containing "
                 "'battery-m-note'; (5) in Finder, create a new folder named "
                 "'battery-m-56' on the Desktop"),
        "setup": lambda: (reset_calculator(),
                          _guarded_reset([Path.home() / "Desktop" / "battery-m-56"],
                                         "battery-m-56.mac-cua-battery"),
                          quit_app("TextEdit", battery_docs_ok=True),
                          quit_app("Notes")),
        "check": lambda: (check_clipboard("battery-m: 56")
                          if check_dir(Path.home() / "Desktop" / "battery-m-56")[0]
                          else check_dir(Path.home() / "Desktop" / "battery-m-56")),
    },
]


def _calc_random() -> dict:
    """A fresh arithmetic instance per run — deterministic check, varied data."""
    a, b, c = (random.randint(2, 19), random.randint(2, 19), random.randint(1, 30))
    return {
        "goal": (f"Open Calculator and compute {a}*{b}+{c}, "
                 "then copy the result to the clipboard"),
        "setup": reset_calculator,
        "check": lambda: check_clipboard(str(a * b + c)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="auto")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", default="/tmp/pilot_battery_result.json")
    ap.add_argument("--record-dir", default=None,
                    help="Record each task's run as an MLX training episode under DIR/<task_id>")
    ap.add_argument("--selftrain", action="store_true",
                    help="After the tasks, train a policy on the recorded episodes (requires --record-dir) "
                         "and smoke-test the local runner — the full pilot→episode→policy loop")
    ap.add_argument("--selftrain-epochs", type=int, default=30)
    args = ap.parse_args()
    if args.selftrain and not args.record_dir:
        ap.error("--selftrain requires --record-dir")

    only = set((os.environ.get("MAC_CUA_BATTERY_TASKS") or "").split(",")) - {""}
    tasks = [t for t in TASKS if not only or t["id"] in only]

    # Pin down input-text mutation — TextEdit/macOS autocapitalizes and
    # substitutes text as the agent types ('alpha' -> 'Alpha'). Only touch
    # the user's prefs when a text-entry task is selected, and restore them
    # on exit so a Calculator-only run changes nothing permanently.
    text_tasks = any(
        t["id"].startswith(("textedit", "notes", "cross_app", "reminders", "carry", "frontier"))
        for t in tasks
    )
    if text_tasks:
        typing_keys = [
            ("com.apple.TextEdit", "CheckSpellingWhileTyping"),
            ("com.apple.TextEdit", "CorrectSpellingAutomatically"),
            ("com.apple.TextEdit", "SmartQuotes"),
            ("com.apple.TextEdit", "SmartDashes"),
            ("com.apple.TextEdit", "TextReplacement"),
            ("NSGlobalDomain", "NSAutomaticCapitalizationEnabled"),
            ("NSGlobalDomain", "NSAutomaticSpellingCorrectionEnabled"),
        ]
        saved_typing = []
        for domain, key in typing_keys:
            cur = subprocess.run(["defaults", "read", domain, key],
                                 capture_output=True, text=True)
            saved_typing.append((domain, key,
                                 cur.stdout.strip() if cur.returncode == 0 else None))
            subprocess.run(["defaults", "write", domain, key, "-bool", "false"],
                           capture_output=True)

        def _restore_typing():
            for domain, key, prev in saved_typing:
                if prev is None:
                    subprocess.run(["defaults", "delete", domain, key],
                                   capture_output=True)
                elif prev in ("0", "1"):
                    # Plain `defaults write` would store "0"/"1" as a string.
                    subprocess.run(["defaults", "write", domain, key, "-bool",
                                    "true" if prev == "1" else "false"],
                                   capture_output=True)
                else:
                    subprocess.run(["defaults", "write", domain, key, prev],
                                   capture_output=True)

        atexit.register(_restore_typing)

    results = []
    for t in tasks:
        # 'instantiate' builds a fresh goal/check pair per run (randomized
        # tasks generate varied training episodes instead of memorizing one).
        spec = dict(t)
        if callable(spec.get("instantiate")):
            spec.update(spec.pop("instantiate")())
        print(f"\n=== {t['id']}: {spec['goal']}", flush=True)
        try:
            spec["setup"]()
        except BatterySkip as e:
            results.append({"id": t["id"], "passed": False, "skipped": True,
                            "agent_ok": None, "stop_reason": "skipped",
                            "steps": 0, "check": str(e), "summary": "",
                            "elapsed_s": 0.0})
            print(f"  -> SKIP {e}", flush=True)
            continue
        except Exception as e:
            print(f"  setup failed: {e}")
        time.sleep(1.0)
        t0 = time.time()
        r = run_agent_task(
            spec["goal"], provider=args.provider, model=args.model,
            max_steps=args.max_steps, vision=args.vision,
            record_dir=(Path(args.record_dir) / f"{t['id']}-{int(t0)}"
                        if args.record_dir else None),
            verify_done=not args.no_verify,
        )
        elapsed = time.time() - t0
        check_ok, check_msg = spec["check"]()
        passed = bool(r.get("ok")) and check_ok
        results.append({
            "id": t["id"],
            "passed": passed,
            "agent_ok": r.get("ok"),
            "stop_reason": r.get("stop_reason"),
            "steps": r.get("steps"),
            "check": check_msg,
            "summary": (r.get("summary") or "")[:200],
            "elapsed_s": round(elapsed, 1),
        })
        print(f"  -> {'PASS' if passed else 'FAIL'} ok={r.get('ok')} "
              f"reason={r.get('stop_reason')} steps={r.get('steps')} {check_msg} ({elapsed:.0f}s)", flush=True)

    passed_n = sum(1 for r in results if r["passed"])
    skipped_n = sum(1 for r in results if r.get("skipped"))
    report = {
        "provider": args.provider,
        "model": args.model,
        "passed": passed_n,
        "skipped": skipped_n,
        "total": len(results),
        "completion_rate": round(passed_n / max(1, len(results)), 3),
        "tasks": results,
    }
    print(f"\n=== BATTERY: {passed_n}/{len(results)} ({report['completion_rate']:.0%}) -> {args.out}")

    selftrain_ok = True
    if args.selftrain:
        # Close the loop: pilot runs -> episodes -> MLX checkpoint -> local runner.
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
        try:
            import train as ml_train
            from runner import MacCUAPolicyRunner
            summary = ml_train.train_policy(
                name="pilot_battery_selftrain",
                datasets_dir=Path(args.record_dir),
                epochs=args.selftrain_epochs,
            )
            model_dir = Path(summary["model_dir"])
            print(f"  [selftrain] checkpoint -> {model_dir}", flush=True)
            runner = MacCUAPolicyRunner(model_dir)
            rres = runner.run(max_steps=5, dry_run=True)
            report["selftrain"] = {
                "model": model_dir.name,
                "train_metrics": summary["train_metrics"],
                "runner_steps": rres["steps"],
                "avg_mlx_ms": rres["avg_mlx_ms"],
                "stop_reason": rres["stop_reason"],
            }
            print(f"  [selftrain] runner dry-run: {rres['steps']} steps, "
                  f"{rres['avg_mlx_ms']}ms/step, stop={rres['stop_reason']}", flush=True)
        except Exception as e:
            report["selftrain"] = {"error": str(e)}
            print(f"  [selftrain] FAILED: {e}", flush=True)
            selftrain_ok = False

    # Atomic temp+rename: a planted symlink at the default /tmp path can't
    # redirect the write (rename replaces the link itself), the old report is
    # never truncated before the new one is ready, and mode 0600 keeps other
    # users out of reports that may quote task content.
    out_path = Path(args.out)
    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=out_path.name + ".", suffix=".tmp")
    try:
        os.fchmod(tmp_fd, 0o600)
        with os.fdopen(tmp_fd, "w") as f:
            f.write(json.dumps(report, indent=2))
        os.replace(tmp_name, args.out)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return 0 if (passed_n == len(results) and selftrain_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())

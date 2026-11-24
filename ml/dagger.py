#!/usr/bin/env python3
"""DAgger flywheel for the mac-cua MLX policy.

The local policy drives the machine live. Confident steps execute (and record)
the policy's own action; steps under --conf are handed to an LLM expert
(planner) whose action executes instead and becomes the training label for
that state — exactly the "label the states the policy actually reaches" data
that plain BC never produces.

Episodes land in the standard Shadow Recorder format (steps.jsonl + meta.json)
so `mac-cua train` picks them up with no extra flags.

Usage:
  .venv/bin/python ml/dagger.py --model pilot_corpus_v7 \
      --task calc_simple --goal "Open Calculator and compute 3*4, copy it" \
      --record-dir ~/.mac-cua/datasets/dagger_round1/calc_simple-1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ML_DIR = Path(__file__).resolve().parent
AGENT_DIR = ML_DIR.parent / "agent"
SDK_DIR = ML_DIR.parent / "sdk" / "python"
for p in (str(ML_DIR), str(AGENT_DIR), str(SDK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mac_cua import MacCUA, MacCUAError  # noqa: E402
from runner import MacCUAPolicyRunner  # noqa: E402
import loop as agent_loop  # noqa: E402  (agent/loop.py: planner + translators)


def _policy_to_dataset_action(pred: dict[str, Any], bounds: dict[str, Any]) -> dict[str, Any]:
    """Dataset-format action for a confident policy step (what it did)."""
    bw = max(1.0, float(bounds.get("w") or 1))
    bh = max(1.0, float(bounds.get("h") or 1))
    bx = float(bounds.get("x") or 0)
    by = float(bounds.get("y") or 0)
    t = pred["type"]
    if t in ("click", "right_click", "double_click"):
        nx, ny = float(pred["norm_x"]), float(pred["norm_y"])
        return {"type": t, "norm_x": nx, "norm_y": ny,
                "x": int(bx + nx * bw), "y": int(by + ny * bh)}
    if t == "scroll":
        return {"type": "scroll", "norm_x": float(pred["norm_x"]), "norm_y": float(pred["norm_y"]),
                "scroll_dx": 0.0, "scroll_dy": float(pred["scroll_dy"])}
    if t == "key":
        parts = [p for p in str(pred["key"]).split("+") if p]
        mods = [m for m in (agent_loop._MOD_ALIASES.get(p) for p in parts[:-1]) if m]
        return {"type": "key", "key_name": (parts[-1] if parts else pred["key"]) or "unknown",
                "modifiers": mods}
    if t == "done":
        return {"type": "done"}
    return {"type": "key", "key_name": "unknown"}


def _exec_policy(mac: MacCUA, pred: dict[str, Any]) -> Any:
    t = pred["type"]
    if t == "click":
        return mac.click(cell=pred["cell"], cell_dx=pred["cell_dx"], cell_dy=pred["cell_dy"], use_ax=True)
    if t == "right_click":
        return mac.click(cell=pred["cell"], cell_dx=pred["cell_dx"], cell_dy=pred["cell_dy"], button="right", use_ax=True)
    if t == "double_click":
        return mac.click(cell=pred["cell"], cell_dx=pred["cell_dx"], cell_dy=pred["cell_dy"], clicks=2, use_ax=True)
    if t == "scroll":
        # Scroll AT the predicted location — the recorded label says that's
        # where the scroll happened, so the exec must match or the pair lies.
        return mac.scroll(dy=pred["scroll_dy"],
                          x=pred["norm_x"], y=pred["norm_y"])
    if t == "key":
        return mac.key(pred["key"]) if pred["key"] != "<none>" else {"skipped": "key action with <none> token"}
    return {"ok": True}


def _exec_expert(mac: MacCUA, act: dict[str, Any]) -> tuple[str, Any]:
    """Dispatch a planner action; returns (atype, result)."""
    atype = str(act.get("action") or "").lower()
    try:
        if atype in ("click", "click_cell", "click_and_verify"):
            kw: dict[str, Any] = {"use_ax": True}
            if act.get("ref"):
                kw["ref"] = act["ref"]
            elif act.get("cell"):
                kw["cell"] = act["cell"]
                if act.get("cell_dx") is not None:
                    kw["cell_dx"] = act["cell_dx"]
                if act.get("cell_dy") is not None:
                    kw["cell_dy"] = act["cell_dy"]
            elif act.get("x") is not None and act.get("y") is not None:
                kw["x"], kw["y"] = act["x"], act["y"]
            if act.get("button"):
                kw["button"] = act["button"]
            if act.get("clicks"):
                kw["clicks"] = act["clicks"]
            return atype, mac.click(**kw)
        if atype == "key":
            return atype, mac.key(str(act.get("combo") or ""))
        if atype == "type":
            kw: dict[str, Any] = {"press_enter": bool(act.get("press_enter"))}
            for k in ("ref", "cell", "cell_dx", "cell_dy", "x", "y", "clear"):
                if act.get(k) is not None:
                    kw[k] = act[k]
            return atype, mac.type(str(act.get("text") or ""), **kw)
        if atype == "scroll":
            return atype, mac.scroll(dx=int(act.get("dx", 0) or 0), dy=int(act.get("dy", 0) or 0))
        if atype == "focus":
            return atype, mac.focus(str(act.get("app") or ""), launch=bool(act.get("launch", True)))
        if atype == "batch":
            return atype, mac.batch(list(act.get("actions") or []))
        if atype == "wait_for":
            wk = {k: v for k, v in act.items() if k in
                  ("timeout_ms", "poll_ms", "ref_gone", "ref_present", "text", "text_gone", "app")}
            return atype, mac.rpc("wait_for", wk)
        if atype == "clipboard_get":
            return atype, mac.rpc("clipboard", {"op": "get"})
        if atype == "done":
            return atype, {"done": True}
    except MacCUAError as exc:
        return atype, {"ok": False, "error": str(exc)}
    return atype, {"ok": False, "error": f"unsupported expert action {atype!r}"}


def _expert_action(goal: str, obs: dict[str, Any], recent: list[str],
                   provider: str, model: str | None) -> dict[str, Any] | None:
    scene = agent_loop.format_scene_graph(obs)
    prompt = (
        f"GOAL: {goal}\n\nRECENT ACTIONS: {' | '.join(recent[-4:]) or '(start)'}\n\n"
        f"CURRENT SCREEN:\n{scene}\n\n"
        "The local policy is UNSURE here. Pick the single best next action."
    )
    try:
        raw = agent_loop.call_llm(provider=provider, model=model or "deepseek-flash",
                                  messages=[{"role": "user", "content": prompt}])
        return agent_loop.extract_json_action(raw)
    except Exception:
        return None


def _record_step(recorded: list[dict[str, Any]], d_act: dict[str, Any], obs: dict[str, Any]) -> None:
    gshape = obs.get("grid_tensor_shape") or []
    app = obs.get("app")
    recorded.append({
        "step": len(recorded),
        "app": app.get("name") if isinstance(app, dict) else str(app or ""),
        "bundle_id": str(obs.get("bundle_id") or (app.get("bundle_id") if isinstance(app, dict) else "") or ""),
        "bounds": obs.get("bounds") or {},
        "grid": {"cols": int(gshape[1]) if len(gshape) > 1 else 24,
                 "rows": int(gshape[0]) if gshape else 14, "micro_sub": 5},
        "element_count": len(obs.get("elements") or []),
        "action": d_act,
        "state_embedding": obs.get("state_embedding") or [],
        "grid_tensor_shape": gshape,
        "grid_tensor": obs.get("grid_tensor") or [],
    })


def run_dagger(*, model_dir: Path, goal: str, task: str | None, provider: str,
               llm_model: str | None, max_steps: int, conf: float,
               record_dir: Path, app: str | None, max_expert: int) -> dict[str, Any]:
    runner = MacCUAPolicyRunner(model_dir, task=task)
    recorded: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    recent: list[str] = []
    recent_sigs: list[tuple] = []
    prev_act: dict[str, Any] | None = None
    stop_reason = "max_steps"
    expert_calls = 0

    with MacCUA(auto_start=True) as mac:
        if app:
            try:
                mac.focus(app, launch=True)
                time.sleep(0.5)
            except MacCUAError:
                pass
        for step in range(max_steps):
            ks = mac.status().get("kill_switch") or {}
            if ks.get("tripped"):
                stop_reason = f"kill_switch: {ks.get('reason', '')}"
                break
            obs = mac.observe(mode="fast", grid_cols=runner.cols, grid_rows=runner.rows,
                              micro_sub=runner.micro_sub, classify_icons=False,
                              include_embeddings=True, include_grid_tensor=True)
            pred = runner.predict(obs, prev_act, step / max(1, max_steps))
            expert_act: dict[str, Any] | None = None
            d_acts: list[dict[str, Any]] = []

            # Confident-but-wrong is the real failure mode: a policy spamming
            # the same action signature (e.g. key presses forever) never dips
            # under --conf, so a repeated action forces the expert too.
            sig = (pred["type"], pred.get("cell"), pred.get("key"))
            recent_sigs.append(sig)
            looping = len(recent_sigs) >= 4 and len(set(recent_sigs[-4:])) == 1

            # An unsure 'done' is still unsure: it must clear the conf floor
            # (or the expert's agreement) before ending the task — otherwise a
            # policy that hallucinates completion exits with ok: true having
            # done nothing. An expert 'done' is accepted as the completion
            # check itself (the expert just saw the screen).
            done_pending = pred["type"] == "done"
            needs_expert = (not pred["action_conf"] >= conf or looping) and expert_calls < max_expert
            if needs_expert:
                # Low confidence / action loop — ask the expert what the right
                # move is and label THIS state with it (DAgger's correction).
                expert_calls += 1
                expert_act = _expert_action(goal, obs, recent, provider, llm_model)
            if expert_act is not None:
                atype, res = _exec_expert(mac, expert_act)
                if str(expert_act.get("action") or "").lower() == "done":
                    _record_step(recorded, {"type": "done"}, obs)
                    stop_reason = "expert_done"
                    trace.append({"step": step, "pred": pred, "expert": expert_act, "done": True})
                    break
                if str(expert_act.get("action") or "").lower() == "batch":
                    # Batch sub-ops change the screen as they run — labeling
                    # them all with the pre-batch obs pairs actions with
                    # screens they never saw. Re-observe between sub-ops so
                    # each label matches the state it actually ran against.
                    subs = [s for s in (expert_act.get("actions") or []) if isinstance(s, dict)]
                    sub_results = ((res or {}).get("results") if isinstance(res, dict) else None) or []
                    by_step: dict[int, Any] = {}
                    for sr in sub_results:
                        if isinstance(sr, dict):
                            try:
                                by_step[int(sr.get("step", -1))] = sr.get("result") or sr
                            except (TypeError, ValueError):
                                continue
                    for i, sub in enumerate(subs):
                        # A batch stops at the first failed sub-op; results for
                        # later ops are absent. Label only executed, successful
                        # ops — never invent steps for ones that never ran.
                        if i not in by_step:
                            break
                        sub_res = by_step[i]
                        if not agent_loop._result_ok(sub_res):
                            break
                        for d in agent_loop._to_dataset_actions(
                                {"action": sub.get("op") or sub.get("action"), **sub},
                                sub_res, obs, str(sub.get("op") or sub.get("action") or "")):
                            _record_step(recorded, d, obs)
                        if i + 1 in by_step:
                            time.sleep(0.12)
                            obs = mac.observe(mode="fast", grid_cols=runner.cols,
                                              grid_rows=runner.rows, micro_sub=runner.micro_sub,
                                              classify_icons=False, include_embeddings=True,
                                              include_grid_tensor=True)
                        else:
                            break
                    d_acts = []
                else:
                    d_acts = agent_loop._to_dataset_actions(expert_act, res, obs, atype)
                recent.append(f"expert:{expert_act.get('action')}:{expert_act.get('cell') or expert_act.get('combo') or expert_act.get('text', '')[:12]}")
                trace.append({"step": step, "pred": pred, "expert": expert_act, "exec": res,
                              "conf": pred["action_conf"]})
            elif done_pending:
                if not pred["action_conf"] >= conf:
                    # Unsure done, no expert answer — ending here would claim
                    # success on a guess; an unsure 'done' is honest failure.
                    stop_reason = f"low_confidence_done: {pred['action_conf']} < {conf}"
                    trace.append({"step": step, "pred": pred, "done_rejected": True})
                    break
                stop_reason = "policy_done"
                _record_step(recorded, {"type": "done"}, obs)
                trace.append({"step": step, "pred": pred, "done": True})
                break
            else:
                try:
                    res = _exec_policy(mac, pred)
                except MacCUAError as exc:
                    res = {"ok": False, "error": str(exc)}
                if isinstance(res, dict) and (res.get("error") or res.get("ok") is False):
                    trace.append({"step": step, "pred": pred, "exec": res, "error": res.get("error")})
                else:
                    d_acts = [_policy_to_dataset_action(pred, obs.get("bounds") or {})]
                recent.append(f"policy:{pred['type']}:{pred['cell']}:{pred['action_conf']}")
                trace.append({"step": step, "pred": pred, "exec": res,
                              "conf": pred["action_conf"]})

            for d in d_acts:
                _record_step(recorded, d, obs)
            prev_act = (d_acts[-1] if d_acts else pred)
            time.sleep(0.15)

    meta = {"task": goal, "task_name": task or "", "source": "dagger",
            "model": model_dir.name, "provider": provider,
            "ok": stop_reason in ("policy_done", "expert_done"),
            "stop_reason": stop_reason, "steps": len(recorded),
            "expert_calls": expert_calls}
    if recorded:
        record_dir.mkdir(parents=True, exist_ok=True)
        # Episode files hold goal text + whatever the expert typed — mode
        # 0600 like the pilot's own recordings (SEC: shared dirs).
        for fname, payload in (
            ("steps.jsonl", "".join(json.dumps(s) + "\n" for s in recorded)),
            ("meta.json", json.dumps(meta, indent=2)),
        ):
            fp = record_dir / fname
            fd = os.open(str(fp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
    return {"ok": meta["ok"], "stop_reason": stop_reason, "recorded_steps": len(recorded),
            "expert_calls": expert_calls, "episode": str(record_dir) if recorded else None,
            "trace": trace}


def main() -> int:
    ap = argparse.ArgumentParser(description="DAgger: policy drives, LLM expert labels low-confidence states")
    ap.add_argument("--model", required=True, help="Policy name under ~/.mac-cua/models or full path")
    ap.add_argument("--task", default=None, help="Task class for goal-conditioned checkpoints")
    ap.add_argument("--goal", required=True)
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--conf", type=float, default=0.5, help="Confidence floor; below this the expert drives")
    ap.add_argument("--max-expert", type=int, default=12, help="Cap on expert LLM calls per run (confidence-dip AND action-loop interventions)")
    ap.add_argument("--record-dir", required=True)
    ap.add_argument("--app", default=None)
    args = ap.parse_args()

    mdir = Path(args.model)
    if not mdir.is_dir():
        from dataset import DEFAULT_MODELS_DIR
        mdir = DEFAULT_MODELS_DIR / args.model
    if not (mdir / "config.json").is_file():
        print(json.dumps({"ok": False, "error": f"Model not found: {mdir}"}))
        return 1
    agent_loop.load_mac_cua_env()
    res = run_dagger(model_dir=mdir, goal=args.goal, task=args.task,
                     provider=args.provider, llm_model=args.llm_model,
                     max_steps=args.max_steps, conf=args.conf,
                     record_dir=Path(args.record_dir), app=args.app,
                     max_expert=args.max_expert)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

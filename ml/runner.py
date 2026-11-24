#!/usr/bin/env python3
"""Closed-loop real-time MLX policy runner for mac-cua (15-20 FPS, hardware kill switch safe)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

ML_DIR = Path(__file__).resolve().parent
PROJ_DIR = ML_DIR.parent
for p in (str(ML_DIR), str(PROJ_DIR / "sdk" / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import ACTION_TYPES, DEFAULT_MODELS_DIR, encode_prev_context, normalize_grid_tensor  # noqa: E402
from mac_cua import MacCUA, MacCUAError  # noqa: E402
from policy import MacCUAPolicy, grid_col_to_letters  # noqa: E402


class MacCUAPolicyRunner:
    def __init__(self, model_dir: Path, task: str | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.model, self.cfg = MacCUAPolicy.load_checkpoint(self.model_dir)
        self.rows = int(self.cfg["grid_rows"])
        self.cols = int(self.cfg["grid_cols"])
        self.micro_sub = int(self.cfg.get("micro_sub", 5))
        self.channels = int(self.cfg.get("grid_channels", 9))
        self.action_types = list(self.cfg.get("action_types", ACTION_TYPES))
        self.key_vocab = list(self.cfg.get("key_vocab", ["<none>"]))
        # Goal-conditioned checkpoints carry the task vocab they trained on.
        # Pick the requested task (or the training --task filter); unknown
        # names fall back to index 0 with a warning the caller sees in config.
        self.task_vocab = list(self.cfg.get("task_vocab", []))
        self.num_tasks = int(self.cfg.get("num_tasks", 0))
        wanted = (task or self.cfg.get("task") or "").strip().lower()
        if self.num_tasks > 0 and wanted in self.task_vocab:
            self._task_idx = self.task_vocab.index(wanted)
        else:
            self._task_idx = 0
        self.task_warning = (
            None if self.num_tasks == 0 or wanted in self.task_vocab or not wanted
            else f"task {wanted!r} not in task_vocab {self.task_vocab} — using index 0"
        )
        # Warm up MLX Metal shader graph once so step 0 runs in <1ms
        _w = self.model(
            mx.zeros((1, 768), dtype=mx.float32),
            mx.zeros((1, self.rows, self.cols, self.channels), dtype=mx.float32),
            mx.zeros((1, 10), dtype=mx.float32),
            mx.array([self._task_idx], dtype=mx.int32) if self.num_tasks > 0 else None,
        )
        mx.eval(_w)

    def predict(self, obs: dict[str, Any], prev_action: dict[str, Any] | None, step_frac: float) -> dict[str, Any]:
        t0 = time.perf_counter()
        emb = np.asarray(obs.get("state_embedding") or np.zeros(768), dtype=np.float32)[None, :]
        grid = normalize_grid_tensor(obs.get("grid_tensor"), rows=self.rows, cols=self.cols, channels=self.channels)[None, :, :, :]
        pctx = encode_prev_context(prev_action, step_frac)[None, :]

        out = self.model(
            mx.array(emb), mx.array(grid), mx.array(pctx),
            mx.array([self._task_idx], dtype=mx.int32) if self.num_tasks > 0 else None,
        )
        mx.eval(out)

        act_probs = np.asarray(mx.softmax(out["action_logits"][0], axis=-1))
        cell_probs = np.asarray(mx.softmax(out["cell_logits"][0], axis=-1))
        act_idx = int(np.argmax(act_probs))
        cell_id = int(np.argmax(cell_probs))
        offsets = np.asarray(out["cell_offsets"][0, cell_id])
        key_idx = int(np.argmax(np.asarray(out["key_logits"][0])))
        scroll_dy = int(round(float(out["scroll_dy"][0].item()) * 10.0))

        r_idx, c_idx = divmod(cell_id, self.cols)
        cell_name = f"{grid_col_to_letters(c_idx)}{r_idx + 1}"
        dx, dy = float(np.clip(offsets[0], 0.0, 1.0)), float(np.clip(offsets[1], 0.0, 1.0))
        atype = self.action_types[act_idx] if act_idx < len(self.action_types) else "click"
        key_tok = self.key_vocab[key_idx] if key_idx < len(self.key_vocab) else "<none>"

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "type": atype,
            "action_conf": round(float(act_probs[act_idx]), 3),
            "cell": cell_name,
            "cell_id": cell_id,
            "cell_conf": round(float(cell_probs[cell_id]), 3),
            "cell_dx": round(dx, 4),
            "cell_dy": round(dy, 4),
            "norm_x": round((c_idx + dx) / self.cols, 4),
            "norm_y": round((r_idx + dy) / self.rows, 4),
            "key": key_tok,
            "scroll_dy": scroll_dy if scroll_dy != 0 else -3,
            "mlx_infer_ms": infer_ms,
        }

    def run(
        self,
        *,
        max_steps: int = 20,
        max_fps: float = 10.0,
        dry_run: bool = True,
        min_conf: float = 0.25,
        app: str | None = None,
        status_file: Path | None = None,
        chunk: int = 1,
    ) -> dict[str, Any]:
        min_interval = 1.0 / max(0.5, max_fps)
        trace: list[dict[str, Any]] = []
        stop_reason = "max_steps"

        def write_status(running: bool, reason: str = "") -> None:
            if status_file is not None:
                status_file.parent.mkdir(parents=True, exist_ok=True)
                status_file.write_text(json.dumps({
                    "running": running,
                    "model": self.model_dir.name,
                    "dry_run": dry_run,
                    "steps_completed": len(trace),
                    "max_steps": max_steps,
                    "stop_reason": reason,
                    "trace": trace[-20:],
                }), encoding="utf-8")

        write_status(True)
        prev_action: dict[str, Any] | None = None
        step = 0
        with MacCUA(auto_start=True) as mac:
            if app:
                try:
                    fr = mac.focus(app, launch=True)
                except Exception as exc:
                    fr = {"focused": False, "error": str(exc)}
                if not fr.get("focused"):
                    write_status(False, "focus_failed")
                    return {"ok": False, "model": self.model_dir.name, "dry_run": dry_run,
                            "error": f"could not focus app {app!r}: {fr.get('error', '')}",
                            "trace": trace, "stop_reason": "focus_failed"}
                time.sleep(0.5)
            while step < max_steps:
                t_loop = time.perf_counter()
                # Check hardware kill switch before every observation round
                ks = mac.status().get("kill_switch") or {}
                if ks.get("tripped"):
                    stop_reason = f"kill_switch: {ks.get('reason', '')}"
                    break

                obs = mac.observe(
                    mode="fast",
                    grid_cols=self.cols,
                    grid_rows=self.rows,
                    micro_sub=self.micro_sub,
                    classify_icons=False,
                    include_embeddings=True,
                    include_grid_tensor=True,
                )
                obs_ms = obs.get("timings_ms", {}).get("total", 0)

                # Action chunking (#25): the policy's prev_ctx recurrence lets
                # it roll out up to `chunk` actions from ONE observation,
                # cutting observe round-trips ~4x on predictable stretches.
                # A conf drop mid-chunk just ends the chunk early and
                # re-observes — it is only fatal at a chunk's first action.
                broke_chunk = False
                for j in range(max(1, chunk)):
                    if step >= max_steps:
                        break
                    pred = self.predict(obs, prev_action, step / max(1, max_steps))
                    exec_res: Any = {"dry_run": True}

                    if pred["type"] == "done":
                        stop_reason = "policy_done"
                        trace.append({"step": step, "obs_ms": obs_ms, "chunk_i": j, **pred, "exec": {"done": True}})
                        write_status(True)
                        broke_chunk = True
                        step += 1
                        break

                    if not dry_run:
                        # not (>=) so NaN confidence can't slip through the floor.
                        if not pred["action_conf"] >= min_conf:
                            if j == 0:
                                stop_reason = f"low_confidence: {pred['action_conf']} < {min_conf} on '{pred['type']}'"
                                trace.append({"step": step, "obs_ms": obs_ms, "chunk_i": j, **pred, "exec": {"skipped": True}})
                                broke_chunk = True
                            else:
                                # End the chunk early — re-observe rather than
                                # fire a guess on a stale screen model.
                                trace.append({"step": step, "obs_ms": obs_ms, "chunk_i": j, **pred, "exec": {"skipped": "chunk_end_low_conf"}})
                            break
                        try:
                            t = pred["type"]
                            # Plain click, not click_and_verify: the runner
                            # re-observes each round, so a miss self-corrects
                            # next iteration — while verify's micro-zoom retry
                            # could click a DIFFERENT control than chosen.
                            if t == "click":
                                exec_res = mac.click(cell=pred["cell"], cell_dx=pred["cell_dx"], cell_dy=pred["cell_dy"], use_ax=True)
                            elif t == "right_click":
                                exec_res = mac.click(cell=pred["cell"], cell_dx=pred["cell_dx"], cell_dy=pred["cell_dy"], button="right", use_ax=True)
                            elif t == "double_click":
                                exec_res = mac.click(cell=pred["cell"], cell_dx=pred["cell_dx"], cell_dy=pred["cell_dy"], clicks=2, use_ax=True)
                            elif t == "scroll":
                                exec_res = mac.scroll(dy=pred["scroll_dy"])
                            elif t == "key":
                                exec_res = mac.key(pred["key"]) if pred["key"] != "<none>" else {"skipped": "key action with <none> token"}
                        except MacCUAError as exc:
                            stop_reason = f"actuation_error: {exc}"
                            trace.append({"step": step, "obs_ms": obs_ms, "chunk_i": j, **pred, "error": str(exc)})
                            broke_chunk = True
                            break

                        # Kill switch between chunk members — mid-chunk the
                        # screen is NOT re-observed, so this is the only
                        # guard against driving on after a human grab.
                        ks2 = mac.status().get("kill_switch") or {}
                        if ks2.get("tripped"):
                            stop_reason = f"kill_switch: {ks2.get('reason', '')}"
                            trace.append({"step": step, "obs_ms": obs_ms, "chunk_i": j, **pred, "exec": exec_res})
                            prev_action = pred
                            step += 1
                            broke_chunk = True
                            break

                    trace.append({"step": step, "obs_ms": obs_ms, "chunk_i": j, **pred, "exec": exec_res})
                    prev_action = pred
                    step += 1
                    write_status(True)

                if broke_chunk and stop_reason != "max_steps":
                    break

                elapsed = time.perf_counter() - t_loop
                if elapsed < min_interval:
                    time.sleep(min_interval - elapsed)

        write_status(False, stop_reason)
        return {
            "ok": stop_reason == "policy_done" or dry_run,
            "model": self.model_dir.name,
            "dry_run": dry_run,
            "steps": len(trace),
            "stop_reason": stop_reason,
            "avg_obs_ms": round(float(np.mean([x["obs_ms"] for x in trace])), 1) if trace else 0.0,
            "avg_mlx_ms": round(float(np.mean([x["mlx_infer_ms"] for x in trace])), 3) if trace else 0.0,
            "trace": trace,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run a trained mac-cua MLX Policy")
    ap.add_argument("--model", required=True, help="Model name under ~/.mac-cua/models or full path")
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--live", action="store_true", help="Actually execute clicks/keys (default is safe dry-run)")
    ap.add_argument("--app", default=None, help="Focus (and launch) this app before running — the context the policy was trained on")
    ap.add_argument("--task", default=None, help="Task class the model was conditioned on (e.g. calc_simple); required to steer goal-conditioned checkpoints")
    ap.add_argument("--chunk", type=int, default=1, help="Predict up to N actions per observation using prev_ctx recurrence (faster, slightly staler state)")
    ap.add_argument("--status-file", default=None)
    args = ap.parse_args()

    mdir = Path(args.model)
    if not mdir.is_dir():
        mdir = DEFAULT_MODELS_DIR / args.model
    if not (mdir / "config.json").is_file():
        print(json.dumps({"ok": False, "error": f"Model not found: {mdir}"}))
        return 1

    runner = MacCUAPolicyRunner(mdir, task=args.task)
    if runner.task_warning:
        print(json.dumps({"warning": runner.task_warning}), file=sys.stderr)
    res = runner.run(
        max_steps=args.max_steps,
        max_fps=args.fps,
        dry_run=not args.live,
        app=args.app,
        status_file=Path(args.status_file) if args.status_file else None,
        chunk=max(1, args.chunk),
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

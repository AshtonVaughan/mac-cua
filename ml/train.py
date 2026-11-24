#!/usr/bin/env python3
"""Train a lightweight MacCUAPolicy in Apple MLX from recorded ShadowRecorder episodes."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import (  # noqa: E402
    ACTION_TO_IDX,
    ACTION_TYPES,
    DEFAULT_DATASETS_DIR,
    DEFAULT_MODELS_DIR,
    load_dataset,
)
from policy import MacCUAPolicy  # noqa: E402


def compute_loss(
    model: MacCUAPolicy,
    state_emb: mx.array,
    grid_tensor: mx.array,
    prev_ctx: mx.array,
    y_action: mx.array,
    y_cell: mx.array,
    y_offset: mx.array,
    y_has_point: mx.array,
    y_key: mx.array,
    y_scroll_dy: mx.array,
    task_idx: mx.array,
) -> mx.array:
    out = model(state_emb, grid_tensor, prev_ctx, task_idx)

    # 1. Action type classification loss
    l_act = mx.mean(nn.losses.cross_entropy(out["action_logits"], y_action))

    # 2. Masked spatial grid cell pointer loss
    pt_mask = y_has_point
    pt_denom = mx.maximum(mx.sum(pt_mask), mx.array(1.0))
    l_cell_all = nn.losses.cross_entropy(out["cell_logits"], y_cell)
    l_cell = mx.sum(l_cell_all * pt_mask) / pt_denom

    # 3. Masked continuous sub-cell (dx, dy) regression. Train/inference parity:
    # inference reads the offset at the PREDICTED cell, so supervise there too —
    # not only at the ground-truth cell (which the argmax may never select).
    b = y_cell.shape[0]
    b_idx = mx.arange(b)
    pred_cell_idx = mx.stop_gradient(mx.argmax(out["cell_logits"], axis=-1))
    l_off_gt = mx.mean((out["cell_offsets"][b_idx, y_cell] - y_offset) ** 2, axis=-1)
    l_off_pr = mx.mean((out["cell_offsets"][b_idx, pred_cell_idx] - y_offset) ** 2, axis=-1)
    l_off_all = 0.5 * (l_off_gt + l_off_pr)
    l_off = mx.sum(l_off_all * pt_mask) / pt_denom

    # 4. Masked key classification loss
    key_mask = (y_action == ACTION_TO_IDX["key"]).astype(mx.float32)
    key_denom = mx.maximum(mx.sum(key_mask), mx.array(1.0))
    l_key = mx.sum(nn.losses.cross_entropy(out["key_logits"], y_key) * key_mask) / key_denom

    # 5. Masked scroll regression loss
    scr_mask = (y_action == ACTION_TO_IDX["scroll"]).astype(mx.float32)
    scr_denom = mx.maximum(mx.sum(scr_mask), mx.array(1.0))
    l_scr = mx.sum(((out["scroll_dy"] - y_scroll_dy) ** 2) * scr_mask) / scr_denom

    return l_act + 1.5 * l_cell + 2.5 * l_off + l_key + 0.5 * l_scr


def evaluate_metrics(model: MacCUAPolicy, ds, idx: np.ndarray) -> dict[str, float]:
    s = mx.array(ds.state_emb[idx])
    g = mx.array(ds.grid_tensor[idx])
    p = mx.array(ds.prev_ctx[idx])
    t = mx.array(ds.task_idx[idx])
    out = model(s, g, p, t)
    mx.eval(out)

    pred_act = np.asarray(mx.argmax(out["action_logits"], axis=-1))
    pred_cell = np.asarray(mx.argmax(out["cell_logits"], axis=-1))
    pred_off_all = np.asarray(out["cell_offsets"])

    y_act = ds.y_action[idx]
    y_cell = ds.y_cell[idx]
    y_pt = ds.y_has_point[idx] > 0.5
    y_off = ds.y_offset[idx]

    act_acc = float(np.mean(pred_act == y_act))
    if np.any(y_pt):
        cell_acc = float(np.mean(pred_cell[y_pt] == y_cell[y_pt]))
        gt_offs = pred_off_all[np.arange(len(idx)), y_cell]
        off_l1 = float(np.mean(np.abs(gt_offs[y_pt] - y_off[y_pt])))
        # Combined pixel-normalized error on predicted cell + predicted offset
        p_row, p_col = pred_cell[y_pt] // ds.grid_cols, pred_cell[y_pt] % ds.grid_cols
        t_row, t_col = y_cell[y_pt] // ds.grid_cols, y_cell[y_pt] % ds.grid_cols
        p_off = pred_off_all[np.arange(len(idx)), pred_cell][y_pt]
        px_err_x = np.abs((p_col + p_off[:, 0]) / ds.grid_cols - (t_col + y_off[y_pt, 0]) / ds.grid_cols)
        px_err_y = np.abs((p_row + p_off[:, 1]) / ds.grid_rows - (t_row + y_off[y_pt, 1]) / ds.grid_rows)
        norm_err = float(np.mean(np.hypot(px_err_x, px_err_y)))
    else:
        cell_acc, off_l1, norm_err = 1.0, 0.0, 0.0

    return {
        "action_acc": round(act_acc * 100.0, 1),
        "cell_top1": round(cell_acc * 100.0, 1),
        "offset_l1": round(off_l1, 4),
        "norm_point_err": round(norm_err, 4),
    }


def benchmark_inference_ms(model: MacCUAPolicy, rows: int, cols: int, channels: int = 9, runs: int = 40) -> float:
    s = mx.zeros((1, 768), dtype=mx.float32)
    g = mx.zeros((1, rows, cols, channels), dtype=mx.float32)
    p = mx.zeros((1, 10), dtype=mx.float32)
    t = mx.zeros((1,), dtype=mx.int32)
    # Warmup
    for _ in range(5):
        out = model(s, g, p, t)
        mx.eval(out)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = model(s, g, p, t)
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return round(times[len(times) // 2], 3)


def train_policy(
    *,
    name: str = "custom_policy",
    task: str | None = None,
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    episodes: list[str] | None = None,
    include_failed: bool = False,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 42,
    status_file: Path | None = None,
    warmup_epochs: int = 3,
    patience: int = 6,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    np.random.seed(seed)
    mx.random.seed(seed)

    ds = load_dataset(datasets_dir=datasets_dir, task_filter=task, episode_ids=episodes, include_failed=include_failed)
    n = ds.size
    # Episode-held-out split: a step-level split leaks context across episodes
    # (the model sees near-identical frames in train and val and cell_top1 reads
    # optimistically). Hold out ~20% of whole episodes instead.
    unique_eps = np.unique(ds.step_episode)
    if len(unique_eps) >= 5 and n >= 30:
        ep_task = {e: int(ds.task_idx[np.where(ds.step_episode == e)[0][0]])
                   for e in np.unique(ds.step_episode)}
        task_counts: dict[int, int] = {}
        for e in np.unique(ds.step_episode):
            task_counts[ep_task[e]] = task_counts.get(ep_task[e], 0) + 1
        # Hold out only episodes whose task still has another episode left in
        # train. A singleton task can never be validation-only: moving it back
        # after the split either empties val or falls back to a step split,
        # which leaks near-identical frames across the boundary.
        eligible = [e for e in np.unique(ds.step_episode) if task_counts[ep_task[e]] > 1]
        ep_perm = np.random.permutation(eligible)
        n_val_eps = max(1, min(int(round(len(unique_eps) * 0.2)), len(eligible))) if eligible else 0
        val_eps = set(ep_perm[:n_val_eps].tolist()) if eligible else set()
        train_tasks = {ep_task[e] for e in np.unique(ds.step_episode) if e not in val_eps}
        for e in list(val_eps):
            if ep_task[e] not in train_tasks:
                val_eps.discard(e)
                train_tasks.add(ep_task[e])
        val_idx = np.where(np.isin(ds.step_episode, list(val_eps)))[0]
        tr_idx = np.where(~np.isin(ds.step_episode, list(val_eps)))[0]
        if len(tr_idx) == 0 or len(val_idx) == 0:
            # No honest episode holdout exists without starving a task; keep
            # episode semantics by validating on train rather than leaking
            # via a step-level split.
            tr_idx = np.random.permutation(n)
            val_idx = tr_idx
    elif n >= 10:
        perm = np.random.permutation(n)
        n_val = max(2, int(round(n * 0.2)))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
    else:
        tr_idx = np.random.permutation(n)
        val_idx = tr_idx

    model = MacCUAPolicy(
        grid_rows=ds.grid_rows,
        grid_cols=ds.grid_cols,
        num_actions=len(ACTION_TYPES),
        num_keys=len(ds.key_vocab),
        num_tasks=len(ds.task_vocab),
        grid_channels=ds.grid_channels,
    )
    mx.eval(model.parameters())

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=1e-4)
    loss_and_grad_fn = nn.value_and_grad(model, compute_loss)

    # Recipe (#26): linear warmup then cosine decay to 5% — a constant 2e-3
    # AdamW rate overfits the small corpus and never settles at the bottom of
    # the basin. Early stopping keeps the best-val checkpoint, not the last.
    def lr_at(ep: int) -> float:
        if warmup_epochs > 0 and ep <= warmup_epochs:
            return lr * ep / warmup_epochs
        t = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        import math
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t))))

    def write_status(obj: dict[str, Any]) -> None:
        if status_file is not None:
            status_file.parent.mkdir(parents=True, exist_ok=True)
            status_file.write_text(json.dumps(obj), encoding="utf-8")

    history: list[dict[str, Any]] = []
    last_loss = 0.0
    best_score = -1.0
    best_epoch = 0
    evals_since_best = 0
    stopped_early = False
    out_dir = models_dir / name
    best_path = out_dir / "_best_weights.safetensors"
    for ep in range(1, epochs + 1):
        optimizer.learning_rate = lr_at(ep)
        np.random.shuffle(tr_idx)
        ep_losses: list[float] = []
        for start in range(0, len(tr_idx), batch_size):
            b_idx = tr_idx[start : start + batch_size]
            loss, grads = loss_and_grad_fn(
                model,
                mx.array(ds.state_emb[b_idx]),
                mx.array(ds.grid_tensor[b_idx]),
                mx.array(ds.prev_ctx[b_idx]),
                mx.array(ds.y_action[b_idx]),
                mx.array(ds.y_cell[b_idx]),
                mx.array(ds.y_offset[b_idx]),
                mx.array(ds.y_has_point[b_idx]),
                mx.array(ds.y_key[b_idx]),
                mx.array(ds.y_scroll_dy[b_idx]),
                mx.array(ds.task_idx[b_idx]),
            )
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            ep_losses.append(float(loss.item()))
        last_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        if ep == 1 or ep % max(1, epochs // 10) == 0 or ep == epochs:
            val_m = evaluate_metrics(model, ds, val_idx)
            rec = {"epoch": ep, "epochs": epochs, "loss": round(last_loss, 4),
                   "lr": round(lr_at(ep), 6), **val_m}
            history.append(rec)
            write_status({"running": ep < epochs, "name": name, "progress": round(ep / epochs, 3), **rec})
            # Early stop on the hard metric pair — cell_top1 is what limits
            # real click accuracy, action_acc saturates early.
            score = float(val_m.get("action_acc", 0)) + float(val_m.get("cell_top1", 0))
            if score > best_score:
                best_score = score
                best_epoch = ep
                evals_since_best = 0
                out_dir.mkdir(parents=True, exist_ok=True)
                model.save_weights(str(best_path))
            else:
                evals_since_best += 1
                if patience > 0 and evals_since_best >= patience:
                    stopped_early = True
                    break

    # Restore the best-val weights, not whatever epoch the loop stopped on.
    if best_path.is_file() and best_epoch > 0:
        model.load_weights(str(best_path))
        best_path.unlink(missing_ok=True)

    tr_metrics = evaluate_metrics(model, ds, tr_idx)
    val_metrics = evaluate_metrics(model, ds, val_idx)
    infer_ms = benchmark_inference_ms(model, ds.grid_rows, ds.grid_cols, ds.grid_channels)
    elapsed_s = round(time.perf_counter() - t0, 2)

    extra_cfg = {
        "name": name,
        "task": task or "",
        "micro_sub": ds.micro_sub,
        "action_types": ACTION_TYPES,
        "key_vocab": ds.key_vocab,
        "task_vocab": ds.task_vocab,
        "grid_channels": ds.grid_channels,
        "episodes": ds.episode_ids,
        "num_steps": ds.size,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    model.save_checkpoint(out_dir, extra_config=extra_cfg)

    summary = {
        "ok": True,
        "name": name,
        "model_dir": str(out_dir),
        "device": str(mx.default_device()),
        "episodes": len(ds.episode_ids),
        "steps": ds.size,
        "grid": f"{ds.grid_cols}x{ds.grid_rows}",
        "epochs": epochs,
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "final_loss": round(last_loss, 4),
        "train_metrics": tr_metrics,
        "val_metrics": val_metrics,
        "infer_p50_ms": infer_ms,
        "elapsed_s": elapsed_s,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_status({"running": False, **summary})
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Train mac-cua MLX Behavioral Cloning Policy")
    ap.add_argument("--name", default="custom_policy")
    ap.add_argument("--task", default=None)
    ap.add_argument("--datasets-dir", default=str(DEFAULT_DATASETS_DIR))
    ap.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    ap.add_argument("--episodes", nargs="*", default=None)
    ap.add_argument("--include-failed", action="store_true",
                    help="Train on pilot runs that ended without success too (default: successful episodes only)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=6, help="Early-stop evals without val improvement (0 = off); best-val weights are restored")
    ap.add_argument("--status-file", default=None)
    args = ap.parse_args()

    res = train_policy(
        name=args.name,
        task=args.task,
        datasets_dir=Path(args.datasets_dir),
        models_dir=Path(args.models_dir),
        episodes=args.episodes,
        include_failed=args.include_failed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        status_file=Path(args.status_file) if args.status_file else None,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

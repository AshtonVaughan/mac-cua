"""Dataset loader for mac-cua Shadow Demonstration Recorder episodes."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_DATASETS_DIR = Path(
    os.environ.get("MAC_CUA_DATASETS_DIR", str(Path.home() / ".mac-cua" / "datasets"))
)
DEFAULT_MODELS_DIR = Path(
    os.environ.get("MAC_CUA_MODELS_DIR", str(Path.home() / ".mac-cua" / "models"))
)

ACTION_TYPES = ["click", "right_click", "double_click", "scroll", "key", "done"]
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTION_TYPES)}
POINT_ACTIONS = {"click", "right_click", "double_click", "scroll"}


def normalize_grid_tensor(grid_raw: Any, rows: int, cols: int, channels: int = 11) -> np.ndarray:
    """Convert nested list [R][C][D] into normalized float32 NHWC tensor.
    v2 tensors have 11 channels ([..., role_idx, rel_cx, rel_cy, label_hash,
    box_area]); v1 episodes carry 9 channels ([..., top_idx, rel_cx, rel_cy])
    and zero-pad the two new channels."""
    arr = np.asarray(grid_raw, dtype=np.float32)
    src_depth = arr.shape[2] if arr.ndim == 3 else 0
    if arr.shape != (rows, cols, channels):
        out = np.zeros((rows, cols, channels), dtype=np.float32)
        if arr.ndim == 3:
            rr = min(rows, arr.shape[0])
            cc = min(cols, arr.shape[1])
            dd = min(channels, arr.shape[2])
            out[:rr, :cc, :dd] = arr[:rr, :cc, :dd]
        arr = out
    else:
        arr = arr.copy()
    # Channel 5 = element count, channel 6 = top_idx (v1) or role_idx/16 (v2);
    # scale v1's unstable index to ~[0, 1] so old data stays sane.
    arr[:, :, 5] = np.log1p(np.maximum(0.0, arr[:, :, 5])) / 3.0
    if src_depth <= 9:
        arr[:, :, 6] = np.clip(arr[:, :, 6] / 200.0, 0.0, 1.0)
    return arr


def format_key_token(action: dict[str, Any]) -> str:
    """Canonical hotkey/key token string (e.g. 'cmd+c', 'return', '7')."""
    kname = str(action.get("key_name") or "").strip().lower()
    if not kname:
        ch = str(action.get("char") or "").strip().lower()
        kname = ch if ch else "unknown"
    mods = [str(m).lower() for m in (action.get("modifiers") or [])]
    # A bare shift+char is just the uppercase form of the same key — dedup it.
    # But as part of a real combo (cmd+shift+z = Redo) shift is semantic.
    if len(mods) == 1 and mods[0] == "shift" and len(kname) == 1:
        mods = []
    if mods:
        return "+".join(mods + [kname])
    return kname


def encode_prev_context(prev_action: dict[str, Any] | None, step_frac: float) -> np.ndarray:
    """10-d temporal context vector describing the immediately preceding action."""
    ctx = np.zeros(10, dtype=np.float32)
    ctx[9] = float(np.clip(step_frac, 0.0, 1.0))
    if not prev_action:
        return ctx
    atype = str(prev_action.get("type", ""))
    if atype in ACTION_TO_IDX:
        ctx[ACTION_TO_IDX[atype]] = 1.0
    ctx[6] = float(np.clip(prev_action.get("norm_x", 0.5), 0.0, 1.0))
    ctx[7] = float(np.clip(prev_action.get("norm_y", 0.5), 0.0, 1.0))
    ctx[8] = float(np.clip(prev_action.get("scroll_dy", 0) / 10.0, -1.0, 1.0))
    return ctx


@dataclass
class EpisodeDataset:
    state_emb: np.ndarray       # (N, 768) float32
    grid_tensor: np.ndarray     # (N, R, C, 9) float32
    prev_ctx: np.ndarray        # (N, 10) float32
    y_action: np.ndarray        # (N,) int32
    y_cell: np.ndarray          # (N,) int32
    y_offset: np.ndarray        # (N, 2) float32
    y_has_point: np.ndarray     # (N,) float32
    y_key: np.ndarray           # (N,) int32
    y_scroll_dy: np.ndarray     # (N,) float32
    grid_rows: int
    grid_cols: int
    micro_sub: int
    key_vocab: list[str]
    episode_ids: list[str]
    step_episode: np.ndarray    # (N,) int32 — index into episode_ids per step
    task_idx: np.ndarray        # (N,) int32 — index into task_vocab per step
    task_vocab: list[str]
    grid_channels: int

    @property
    def size(self) -> int:
        return int(self.state_emb.shape[0])


def discover_episodes(
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    task_filter: str | None = None,
    episode_ids: list[str] | None = None,
    include_failed: bool = False,
) -> list[Path]:
    if not datasets_dir.is_dir():
        return []
    wanted = set(episode_ids or [])
    task_sub = (task_filter or "").strip().lower()
    paths: list[Path] = []
    # Episodes may live one level down (flat) or deeper (grouped dirs like
    # datasets/battery_round2/<task>-<ts>) — find every dir that holds one.
    entries = sorted(
        sf.parent for sf in datasets_dir.rglob("steps.jsonl")
        if sf.is_file() and sf.stat().st_size > 0
    )
    for entry in entries:
        steps_file = entry / "steps.jsonl"
        if wanted and entry.name not in wanted and str(entry.relative_to(datasets_dir)) not in wanted:
            # Leaf names collide across groups — a group-qualified selection
            # ('battery_round2/calc_simple-123') picks exactly one.
            continue
        if not include_failed:
            # Pilot-recorded episodes mark meta.ok — a failed run's trajectory
            # teaches flailing, so exclude it from imitation data by default.
            # Episodes with no "ok" key (ShadowRecorder demos) stay.
            meta_file = entry / "meta.json"
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text())
                    # DAgger episodes stay: their low-conf expert corrections
                    # are valid labels even when the run didn't finish.
                    if meta.get("ok") is False and meta.get("source") != "dagger":
                        continue
                except Exception:
                    pass
        if task_sub:
            meta_file = entry / "meta.json"
            task_val = entry.name.lower()
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text())
                    task_val = str(meta.get("task", task_val)).lower()
                except Exception:
                    pass
            if task_sub not in task_val and task_sub not in entry.name.lower():
                continue
        paths.append(entry)
    return paths


_LEAD_TS = re.compile(r"^\d{8}_\d{6}_?")
_TRAIL_TS = re.compile(r"[-_]\d{6,}$")


def episode_task_label(ep_dir: Path) -> str:
    """Task class for conditioning: meta.task_name, else dir name with the
    timestamp suffix stripped ('calc_simple-1795521026' -> 'calc_simple',
    '20261124_014054_gauntlet_ml' -> 'gauntlet_ml')."""
    meta_file = ep_dir / "meta.json"
    if meta_file.is_file():
        try:
            tn = json.loads(meta_file.read_text()).get("task_name")
            if tn:
                return str(tn).strip().lower()
        except Exception:
            pass
    name = _LEAD_TS.sub("", ep_dir.name)
    name = _TRAIL_TS.sub("", name)
    return name.strip().lower() or "unknown"


def load_dataset(
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    task_filter: str | None = None,
    episode_ids: list[str] | None = None,
    target_rows: int | None = None,
    target_cols: int | None = None,
    include_failed: bool = False,
) -> EpisodeDataset:
    ep_dirs = discover_episodes(datasets_dir, task_filter=task_filter, episode_ids=episode_ids, include_failed=include_failed)
    if not ep_dirs:
        raise ValueError(f"No recorded episodes found in {datasets_dir} (task_filter={task_filter!r})")

    raw_episodes: list[tuple[str, list[dict[str, Any]], str]] = []
    inferred_rows = target_rows
    inferred_cols = target_cols
    inferred_micro = 5
    inferred_channels: int | None = None
    key_set: set[str] = set()

    for ep in ep_dirs:
        steps: list[dict[str, Any]] = []
        with (ep / "steps.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                steps.append(obj)
                if inferred_rows is None or inferred_cols is None:
                    g = obj.get("grid") or {}
                    inferred_rows = int(g.get("rows", 14))
                    inferred_cols = int(g.get("cols", 24))
                    inferred_micro = int(g.get("micro_sub", 5))
                shp = obj.get("grid_tensor_shape")
                if isinstance(shp, list) and len(shp) == 3:
                    inferred_channels = max(inferred_channels or 0, int(shp[2]))
                act = obj.get("action") or {}
                if act.get("type") == "key":
                    key_set.add(format_key_token(act))
        if steps:
            raw_episodes.append((ep.name, steps, episode_task_label(ep)))

    if not raw_episodes:
        raise ValueError("Selected episodes contain zero valid steps.")

    rows = int(inferred_rows or 14)
    cols = int(inferred_cols or 24)
    channels = int(inferred_channels or 11)
    key_vocab = ["<none>"] + sorted(key_set)
    key_to_idx = {k: i for i, k in enumerate(key_vocab)}
    task_vocab = sorted({t for _, _, t in raw_episodes})
    task_to_idx = {t: i for i, t in enumerate(task_vocab)}

    embs, grids, ctxs = [], [], []
    y_act, y_cell, y_off, y_pt, y_key, y_scr = [], [], [], [], [], []
    step_eps: list[int] = []
    step_tasks: list[int] = []
    loaded_ids: list[str] = []

    for ep_i, (ep_id, steps, task_label) in enumerate(raw_episodes):
        loaded_ids.append(ep_id)
        prev_act: dict[str, Any] | None = None
        total = max(1, len(steps))
        for i, st in enumerate(steps):
            emb = np.asarray(st.get("state_embedding") or np.zeros(768), dtype=np.float32)
            if emb.shape[0] != 768:
                fixed = np.zeros(768, dtype=np.float32)
                n = min(768, emb.shape[0])
                fixed[:n] = emb[:n]
                emb = fixed

            grid = normalize_grid_tensor(st.get("grid_tensor"), rows=rows, cols=cols, channels=channels)
            act = st.get("action") or {}
            atype = str(act.get("type", "click"))
            a_idx = ACTION_TO_IDX.get(atype, 0)

            # Recompute cell_id cleanly in target (rows, cols) if episode grid differed
            nx = float(np.clip(act.get("norm_x", 0.5), 0.0, 0.9999))
            ny = float(np.clip(act.get("norm_y", 0.5), 0.0, 0.9999))
            fx, fy = nx * cols, ny * rows
            c_idx = min(cols - 1, max(0, int(fx)))
            r_idx = min(rows - 1, max(0, int(fy)))
            dx = float(np.clip(fx - c_idx, 0.0, 1.0))
            dy = float(np.clip(fy - r_idx, 0.0, 1.0))

            embs.append(emb)
            grids.append(grid)
            ctxs.append(encode_prev_context(prev_act, i / total))
            y_act.append(a_idx)
            y_cell.append(r_idx * cols + c_idx)
            y_off.append([dx, dy])
            y_pt.append(1.0 if atype in POINT_ACTIONS else 0.0)
            y_key.append(key_to_idx.get(format_key_token(act), 0) if atype == "key" else 0)
            y_scr.append(float(np.clip(act.get("scroll_dy", 0) / 10.0, -1.0, 1.0)))
            step_eps.append(ep_i)
            step_tasks.append(task_to_idx[task_label])
            prev_act = act

    return EpisodeDataset(
        state_emb=np.stack(embs, axis=0).astype(np.float32),
        grid_tensor=np.stack(grids, axis=0).astype(np.float32),
        prev_ctx=np.stack(ctxs, axis=0).astype(np.float32),
        y_action=np.asarray(y_act, dtype=np.int32),
        y_cell=np.asarray(y_cell, dtype=np.int32),
        y_offset=np.asarray(y_off, dtype=np.float32),
        y_has_point=np.asarray(y_pt, dtype=np.float32),
        y_key=np.asarray(y_key, dtype=np.int32),
        y_scroll_dy=np.asarray(y_scr, dtype=np.float32),
        grid_rows=rows,
        grid_cols=cols,
        micro_sub=inferred_micro,
        key_vocab=key_vocab,
        episode_ids=loaded_ids,
        step_episode=np.asarray(step_eps, dtype=np.int32),
        task_idx=np.asarray(step_tasks, dtype=np.int32),
        task_vocab=task_vocab,
        grid_channels=channels,
    )

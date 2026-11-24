"""Lightweight Apple Silicon MLX Spatial-Grid Behavioral Cloning Policy (<0.5ms inference on M6)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn


def grid_col_to_letters(index: int) -> str:
    n = max(0, int(index))
    s = ""
    while True:
        s = chr(65 + (n % 26)) + s
        n = (n // 26) - 1
        if n < 0:
            break
    return s


class MacCUAPolicy(nn.Module):
    """CoordConv + FiLM + Bilinear Spatial Pointer Policy in Apple MLX:
      (state_emb [B, 768], grid_tensor [B, R, C, 9], prev_ctx [B, 10])
        -> action_logits [B, 6]
        -> cell_logits   [B, R*C]        (direct spatial attention over 24x14 grid)
        -> cell_offsets  [B, R*C, 2]     (continuous (dx, dy) in [0, 1] per cell -> 1px precision)
        -> key_logits    [B, num_keys]
        -> scroll_dy     [B, 1]
    """

    def __init__(
        self,
        grid_rows: int = 14,
        grid_cols: int = 24,
        num_actions: int = 6,
        num_keys: int = 16,
        state_dim: int = 768,
        prev_dim: int = 10,
        hidden_dim: int = 128,
        conv_dim: int = 64,
        num_tasks: int = 0,
        task_dim: int = 32,
        grid_channels: int = 9,
    ) -> None:
        super().__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.num_actions = num_actions
        self.num_keys = max(1, num_keys)
        self.state_dim = state_dim
        self.prev_dim = prev_dim
        self.hidden_dim = hidden_dim
        self.conv_dim = conv_dim
        self.num_tasks = num_tasks
        self.task_dim = task_dim

        # Balanced two-stream global context encoder (semantic screen + temporal history)
        self.state_fc = nn.Linear(state_dim, 96)
        self.prev_fc = nn.Linear(prev_dim, 32)
        # Goal conditioning: a learned task-class embedding joins the context,
        # so the same screen can drive different actions per task (FiLM below
        # modulates the conv features with it).
        if num_tasks > 0:
            self.task_emb = nn.Embedding(num_tasks, task_dim)
        ctx_dim = 96 + 32 + (task_dim if num_tasks > 0 else 0)
        self.ctx_ln = nn.LayerNorm(ctx_dim)
        self.ctx_proj = nn.Linear(ctx_dim, hidden_dim) if ctx_dim != hidden_dim else None
        self.ctx_fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.grid_channels = grid_channels

        # CoordConv (grid_channels + 2 normalized x/y coord channels) + learnable 2D pos emb
        self.conv_in = nn.Conv2d(grid_channels + 2, conv_dim, kernel_size=3, padding=1)
        self.pos_emb = mx.random.normal((1, grid_rows, grid_cols, conv_dim)) * 0.05
        self.film_proj = nn.Linear(hidden_dim, conv_dim * 2)
        self.conv_res = nn.Conv2d(conv_dim, conv_dim, kernel_size=3, padding=1)
        self.conv_proj = nn.Conv2d(conv_dim, 32, kernel_size=1)

        # Bilinear query-key spatial pointer + residual conv logit + continuous (dx, dy) head
        self.ptr_query = nn.Linear(hidden_dim, 32)
        self.cell_bias_head = nn.Conv2d(32, 1, kernel_size=1)
        self.offset_head = nn.Conv2d(32, 2, kernel_size=1)

        # Global action / key / scroll heads
        self.fuse_fc = nn.Linear(hidden_dim + 64, 64)
        self.action_head = nn.Linear(64, num_actions)
        self.key_head = nn.Linear(64, self.num_keys)
        self.scroll_head = nn.Linear(64, 1)

    def _coord_channels(self, batch: int, rows: int, cols: int) -> mx.array:
        ys = mx.linspace(-1.0, 1.0, rows).reshape((1, rows, 1, 1))
        xs = mx.linspace(-1.0, 1.0, cols).reshape((1, 1, cols, 1))
        yy = mx.broadcast_to(ys, (batch, rows, cols, 1))
        xx = mx.broadcast_to(xs, (batch, rows, cols, 1))
        return mx.concatenate([xx, yy], axis=-1)

    def __call__(
        self,
        state_emb: mx.array,
        grid_tensor: mx.array,
        prev_ctx: mx.array,
        task_idx: mx.array | None = None,
    ) -> dict[str, mx.array]:
        b, r, c, _ = grid_tensor.shape
        s_h = nn.gelu(self.state_fc(state_emb))
        p_h = nn.gelu(self.prev_fc(prev_ctx))
        parts = [s_h, p_h]
        if self.num_tasks > 0:
            if task_idx is None:
                task_idx = mx.zeros((b,), dtype=mx.int32)
            parts.append(nn.gelu(self.task_emb(task_idx)))
        ctx = nn.gelu(self.ctx_ln(mx.concatenate(parts, axis=-1)))
        if self.ctx_proj is not None:
            ctx = nn.gelu(self.ctx_proj(ctx))
        ctx = ctx + nn.gelu(self.ctx_fc2(ctx))

        # CoordConv + learnable 2D spatial embeddings + FiLM global conditioning
        coords = self._coord_channels(b, r, c)
        g_in = mx.concatenate([grid_tensor, coords], axis=-1)
        h = nn.gelu(self.conv_in(g_in)) + self.pos_emb
        film = self.film_proj(ctx)
        gamma, beta = mx.split(film, 2, axis=-1)
        h = h * (1.0 + gamma[:, None, None, :]) + beta[:, None, None, :]
        h = h + nn.gelu(self.conv_res(h))
        feat = nn.gelu(self.conv_proj(h))  # [B, R, C, 32]

        # Bilinear pointer attention + local spatial score -> [B, R*C]
        q = self.ptr_query(ctx)[:, None, None, :]  # [B, 1, 1, 32]
        attn_map = mx.sum(feat * q, axis=-1, keepdims=True) * (32.0 ** -0.5)
        cell_logits = (attn_map + self.cell_bias_head(feat)).reshape((b, -1))
        cell_offsets = mx.sigmoid(self.offset_head(feat)).reshape((b, -1, 2))

        # Pooled spatial + global context for action type, key, and scroll
        p_avg = mx.mean(feat, axis=(1, 2))
        p_max = mx.max(feat, axis=(1, 2))
        fused = nn.gelu(self.fuse_fc(mx.concatenate([ctx, p_avg, p_max], axis=-1)))

        return {
            "action_logits": self.action_head(fused),
            "cell_logits": cell_logits,
            "cell_offsets": cell_offsets,
            "key_logits": self.key_head(fused),
            "scroll_dy": mx.tanh(self.scroll_head(fused)).squeeze(-1),
        }

    def save_checkpoint(self, model_dir: Path, extra_config: dict[str, Any] | None = None) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        self.save_weights(str(model_dir / "weights.safetensors"))
        cfg = {
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "num_actions": self.num_actions,
            "num_keys": self.num_keys,
            "state_dim": self.state_dim,
            "prev_dim": self.prev_dim,
            "hidden_dim": self.hidden_dim,
            "conv_dim": self.conv_dim,
            "num_tasks": self.num_tasks,
            "task_dim": self.task_dim,
            "grid_channels": self.grid_channels,
            **(extra_config or {}),
        }
        (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, model_dir: Path) -> tuple["MacCUAPolicy", dict[str, Any]]:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model = cls(
            grid_rows=int(cfg["grid_rows"]),
            grid_cols=int(cfg["grid_cols"]),
            num_actions=int(cfg["num_actions"]),
            num_keys=int(cfg["num_keys"]),
            state_dim=int(cfg.get("state_dim", 768)),
            prev_dim=int(cfg.get("prev_dim", 10)),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            conv_dim=int(cfg.get("conv_dim", 64)),
            num_tasks=int(cfg.get("num_tasks", 0)),
            task_dim=int(cfg.get("task_dim", 32)),
            grid_channels=int(cfg.get("grid_channels", 9)),
        )
        model.load_weights(str(model_dir / "weights.safetensors"))
        mx.eval(model.parameters())
        return model, cfg

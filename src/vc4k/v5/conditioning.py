"""v5 conditioning modules: global style, masked values, window-plan tokens."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _zero_init(module: nn.Linear) -> None:
    nn.init.zeros_(module.weight)
    nn.init.zeros_(module.bias)


class StyleConditioner(nn.Module):
    """Encode a masked 7D style vector into one d_model condition.

    A blank dimension is represented by a learned ``unknown`` vector, not by zero. The final
    projection is zero-initialised, so a v5 model with a fresh conditioner starts from the
    warm-started backbone's behaviour and learns the condition from there.
    """

    def __init__(self, d_model: int, n_dims: int = 7, hidden: int | None = None):
        super().__init__()
        hidden = hidden or d_model * 2
        self.n_dims = int(n_dims)
        self.value = nn.ModuleList([nn.Linear(1, d_model) for _ in range(self.n_dims)])
        self.unknown = nn.Parameter(torch.zeros(self.n_dims, d_model))
        self.mask_proj = nn.Linear(self.n_dims, d_model)
        self.out = nn.Sequential(
            nn.Linear(d_model * 2, hidden), nn.SiLU(), nn.Linear(hidden, d_model),
        )
        _zero_init(self.out[-1])

    def forward(self, style: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if style.ndim != 2 or style.shape[1] != self.n_dims:
            raise ValueError(f"style must be [B, {self.n_dims}], got {tuple(style.shape)}")
        if mask is None:
            mask = torch.ones_like(style)
        mask = mask.to(device=style.device, dtype=style.dtype)
        if mask.shape != style.shape:
            raise ValueError(f"mask must be {tuple(style.shape)}, got {tuple(mask.shape)}")
        # NaN is never a valid user value; treat it as missing instead of letting it poison the
        # whole batch.
        values = torch.nan_to_num(style, nan=0.0, posinf=0.0, neginf=0.0)
        embeddings = []
        for dim in range(self.n_dims):
            present = mask[:, dim].unsqueeze(-1)
            value = self.value[dim](values[:, dim].unsqueeze(-1))
            unknown = self.unknown[dim].unsqueeze(0).expand_as(value)
            embeddings.append(torch.where(present > 0, value, unknown))
        stacked = torch.stack(embeddings, dim=1).sum(dim=1)
        mask_embedding = self.mask_proj(mask)
        return self.out(torch.cat([stacked, mask_embedding], dim=-1))


class FiLMAdapter(nn.Module):
    """Feature-wise affine conditioning with an identity initialisation.

    ``h -> h * (1 + gamma) + beta``; the last linear layer is zero, so a freshly initialised
    adapter is exactly the identity. ``cond`` may be [B, d] or [B, L, d].
    """

    def __init__(self, d_model: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or d_model * 2
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden), nn.SiLU(), nn.Linear(hidden, 2 * d_model),
        )
        _zero_init(self.net[-1])

    def forward(self, hidden: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        if cond.shape[1] == 1 and hidden.shape[1] > 1:
            cond = cond.expand(-1, hidden.shape[1], -1)
        if cond.shape[:2] != hidden.shape[:2]:
            raise ValueError(
                f"condition {tuple(cond.shape[:2])} does not match hidden {tuple(hidden.shape[:2])}"
            )
        gamma, beta = self.net(cond).chunk(2, dim=-1)
        return hidden * (1.0 + gamma) + beta


class WindowPlanEncoder(nn.Module):
    """Turn per-window raw plan values into d_model tokens with temporal context."""

    def __init__(self, d_model: int, channels: int = 6, nhead: int = 4, layers: int = 2,
                 max_windows: int = 256, dropout: float = 0.0, local_radius: int = 2):
        super().__init__()
        if d_model % nhead != 0:
            nhead = 1
        self.channels = int(channels)
        self.max_windows = int(max_windows)
        self.local_radius = int(local_radius)
        self.inp = nn.Linear(channels, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_windows, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, d_model * 4, dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        # Nested tensors are a CPU small-batch optimisation that also emits a warning on every
        # construction; this model is used on GPU whole-song batches, so keep the simple path.
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, plan: torch.Tensor) -> torch.Tensor:
        if plan.ndim != 3 or plan.shape[-1] != self.channels:
            raise ValueError(
                f"plan must be [B, W, {self.channels}], got {tuple(plan.shape)}"
            )
        windows = plan.shape[1]
        if windows > self.max_windows:
            raise ValueError(f"plan has {windows} windows > max_windows={self.max_windows}")
        x = self.inp(plan) + self.pos[:, :windows]
        mask = None
        if self.local_radius > 0:
            index = torch.arange(windows, device=x.device)
            mask = (index[:, None] - index[None, :]).abs() > self.local_radius
        return self.out(self.encoder(x, mask=mask))


class WindowPlanHead(nn.Module):
    """Predict raw window-plan values from pooled encoder memory."""

    def __init__(self, d_model: int, channels: int = 6, window_bars: int = 8):
        super().__init__()
        self.channels = int(channels)
        self.window_bars = int(window_bars)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, channels),
        )

    @staticmethod
    def pool_windows(memory: torch.Tensor, bar_slots: list[int] | None, n_windows: int,
                     window_bars: int, conv_stride: int) -> torch.Tensor:
        """Mean-pool memory into ``n_windows`` windows, respecting per-bar mel spans."""
        batch, length, dim = memory.shape
        if n_windows < 1:
            raise ValueError("n_windows must be >= 1")
        if bar_slots:
            frames = [max(0, int(slots) // max(1, conv_stride)) for slots in bar_slots]
            prefix = [0]
            for frames_i in frames:
                prefix.append(prefix[-1] + frames_i)
            usable = min(prefix[-1], length)
            pooled = []
            for window in range(n_windows):
                start_bar = window * window_bars
                end_bar = min(start_bar + window_bars, len(frames))
                start = min(prefix[min(start_bar, len(frames))], usable)
                end = min(prefix[end_bar], usable)
                if end <= start:
                    pooled.append(memory.new_zeros(batch, dim))
                else:
                    pooled.append(memory[:, start:end].mean(dim=1))
            return torch.stack(pooled, dim=1)
        # No per-bar spans (e.g. a synthetic smoke test): split the memory evenly.
        boundaries = torch.linspace(0, length, n_windows + 1, device=memory.device).long()
        pooled = []
        for window in range(n_windows):
            start, end = int(boundaries[window]), int(boundaries[window + 1])
            if end <= start:
                pooled.append(memory.new_zeros(batch, dim))
            else:
                pooled.append(memory[:, start:end].mean(dim=1))
        return torch.stack(pooled, dim=1)

    def forward(self, memory: torch.Tensor, bar_slots: list[int] | None, n_windows: int,
                conv_stride: int) -> torch.Tensor:
        pooled = self.pool_windows(
            memory, bar_slots, n_windows, self.window_bars, conv_stride,
        )
        return self.net(pooled)


def n_windows_for(bar_slots: list[int] | None, n_bars: int, window_bars: int) -> int:
    """Number of 8-bar windows for a chart; at least one."""
    bars = len(bar_slots) if bar_slots else int(n_bars)
    return max(1, math.ceil(max(bars, 1) / max(window_bars, 1)))

#!/usr/bin/env python3
"""CPU smoke test for the v5 style + window-plan model."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vc4k.dataset import Example
from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE, HOLD_HEAD, NONE, TAP
from vc4k.v5 import V5Model, v5_batch_loss


def main() -> int:
    torch.manual_seed(0)
    model = V5Model(
        n_mels=8, d_model=32, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
        dropout=0.0, max_bars=64, max_audio_tokens=256, max_tokens=256,
        cross_band=8, rope=False, state_head="joint", window_bars=2,
        window_channels=6, window_layers=1, max_windows=8, film_hidden=64,
    )
    heads = [HEAD_BAR, HEAD_POS_BASE + 0, HEAD_POS_BASE + 4, HEAD_BAR,
             HEAD_POS_BASE + 2, HEAD_BAR]
    states = [
        [NONE, NONE, NONE, NONE],
        [TAP, NONE, NONE, TAP],
        [HOLD_HEAD, NONE, TAP, NONE],
        [NONE, NONE, NONE, NONE],
        [TAP, NONE, NONE, NONE],
        [NONE, NONE, NONE, NONE],
    ]
    example = Example(
        mel=torch.randn(128, 8).numpy(),
        head_ids=heads,
        state_ids=states,
        difficulty=5.5,
        meter=4,
        start_bar=0,
        n_bars=2,
        bar_slots=[8, 8],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    loss, parts = v5_batch_loss(
        model, example, style=torch.randn(1, 7), style_mask=torch.ones(1, 7),
        band=8, enc_band=16, return_parts=True,
    )
    loss.backward()
    optimizer.step()
    print("train", {key: round(value, 4) if isinstance(value, float) else value
                     for key, value in parts.items()}, "total", round(float(loss.detach()), 4))

    model.eval()
    with torch.no_grad():
        gen_heads, gen_states = model.generate(
            torch.randn(1, 128, 8), torch.tensor([[5.5]]), bars=2, max_steps=16,
            meter=4, band=8, enc_band=16, bar_slots=[8, 8], temperature=0.0,
            style=torch.randn(1, 7), style_mask=torch.ones(1, 7),
            window_plan=torch.rand(1, 1, 6), max_hold_beats=32,
        )
    print("generate", "tokens", len(gen_heads), "first", gen_heads[0],
          "states", len(gen_states))
    print("parameters", sum(p.numel() for p in model.parameters()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

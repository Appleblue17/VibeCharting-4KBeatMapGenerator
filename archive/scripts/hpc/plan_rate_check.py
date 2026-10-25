#!/usr/bin/env python3
"""Isolate the row-rate mechanism: constant plan, short decode, count rows.

Bypasses the head and the song profile. If a constant rows/bar target does not produce that many
rows per bar with the direct-role blend, the cap is in the decode, not in the plan head.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import numpy as np
import torch

from vc4k.dataset import PLAN_ROWS_SCALE, bar_slot_spans, crop_mel
from vc4k.model import load_state
from vc4k.osu import load
from vc4k.samples import parse_stem_strides, read_difficulty
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import HEAD_BAR, first_bar_of
from vc4k.train import build_model, resolve_device


def build(ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    config = checkpoint.get("config", {})
    state = checkpoint["state_dict"]
    model = build_model(
        d_model=config.get("d_model", 64), nhead=4,
        enc_layers=config.get("layers", 2), dec_layers=config.get("layers", 2),
        conv_stride=config.get("conv_stride", 4),
        stem_strides=parse_stem_strides(config.get("stem_strides")),
        dropout=0.0, max_bars=state["bar_pos.weight"].shape[0],
        max_audio_tokens=(state["enc_pos.weight"].shape[0] if "enc_pos.weight" in state
                          else config.get("max_audio_tokens", 16384)),
        max_tokens=(state["dec_pos.weight"].shape[0] if "dec_pos.weight" in state
                    else config.get("max_tokens", 16384)),
        difficulty_in_decoder=config.get("difficulty_in_decoder", True),
        head_mode="single" if "head_out.weight" in state else "factored",
        state_head="joint" if "state_joint_out.weight" in state else "independent",
        use_summaries=config.get("use_summaries", True),
        time_embed=config.get("time_embed", "dec_bar_pos.weight" in state),
        model_version=config.get("model_version", "v1"),
        cross_band=config.get("cross_band", 32),
        rope=config.get("rope", False),
        plan_window_bars=config.get("plan_window_bars", 0),
        plan_inject=config.get("plan_inject", "hidden"),
        plan_global_context=config.get("plan_global_context", False),
        plan_centre=True,
    )
    load_state(model, state)
    model.to(device).eval()
    return model, config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--song", required=True)
    parser.add_argument("--rows", type=float, default=15.0)
    parser.add_argument("--bars", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = resolve_device(args.device)
    model, config = build(args.ckpt, device)
    model.plan_struct_blend = 1.0
    model.plan_bias_scale.data = torch.tensor([1.0, 0.0, 0.0], device=device)
    folder = Path(args.data_root) / args.song
    beatmap = load(sorted(folder.glob("*.osu"))[0])
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.load(Path(args.cache) / (args.song + ".npy"))
    first = first_bar_of(beatmap, schedule)
    spans = bar_slot_spans(schedule, first, first + args.bars - 1)
    crop = crop_mel(mel, schedule, first, args.bars)
    plan = torch.tensor([[[math.log1p(args.rows) / PLAN_ROWS_SCALE, 0.0, 0.0]]],
                        device=device)
    heads, states = model.generate(
        torch.tensor(crop[None], dtype=torch.float32, device=device),
        torch.tensor([[read_difficulty(folder)]], dtype=torch.float32, device=device),
        bars=args.bars, meter=schedule.meter_of_bar(first),
        band=config.get("band", 16), enc_band=config.get("enc_band", 64),
        bar_slots=spans, temperature=1.0, seed=args.seed, plan=plan, max_steps=args.bars * 64)
    rows = sum(1 for h in heads if h != HEAD_BAR)
    bars = sum(1 for h in heads if h == HEAD_BAR)
    print("target {:.1f} rows/bar -> {} rows over {} bars ({:.1f}/bar)".format(
        args.rows, rows, bars, rows / max(bars, 1)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

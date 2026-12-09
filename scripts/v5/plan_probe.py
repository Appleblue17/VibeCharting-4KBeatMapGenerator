#!/usr/bin/env python3
"""Plan-authority probe for v5: predicted vs zero vs oracle window plan."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from vc4k.audio import log_mel_for_song
from vc4k.dataset import bar_slot_spans, crop_mel, whole_song_example
from vc4k.osu import load
from vc4k.samples import find_audio, read_difficulty
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import R, decode_notes, first_audible_bar, first_bar_of, from_ids
from vc4k.v5 import window_features
from generate import build_model, parse_style


def count_metrics(tokens, bar_slots, first, schedule):
    notes = list(decode_notes(tokens, schedule, first_bar=first))
    rows = len({round(note.beat * R) for note in notes})
    cells = len(notes)
    bars = max(len(bar_slots), 1)
    return {
        "notes": cells,
        "rows": rows,
        "rows_per_bar": rows / bars,
        "cells_per_row": cells / rows if rows else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--osu", required=True)
    parser.add_argument("--style", default=None)
    parser.add_argument("--modes", default="predicted,zero,oracle")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from vc4k.train import resolve_device
    device = resolve_device(args.device)
    model, config = build_model(args.ckpt, device)
    style_values, style_mask = parse_style(args.style)
    style = None if style_values is None else torch.tensor([style_values], device=device)
    mask = None if style_mask is None else torch.tensor([style_mask], device=device)

    beatmap = load(args.osu)
    schedule = TimingSchedule.from_beatmap(beatmap)
    audio = find_audio(Path(args.osu).parent)
    mel, _ = log_mel_for_song(audio, schedule)
    difficulty = read_difficulty(Path(args.osu).parent)
    first = first_audible_bar(schedule, first_bar_of(beatmap, schedule))
    last_bar = max(first, schedule.bar_and_beat((len(mel) - 1) / R)[0])
    bar_slots = bar_slot_spans(schedule, first, last_bar)
    crop = crop_mel(mel, schedule, first, last_bar - first + 1)
    example = whole_song_example(beatmap, schedule, mel, difficulty=difficulty, window="audio")
    teacher = window_features(example.head_ids, example.state_ids, model.window_bars)
    teacher_t = torch.tensor([teacher], dtype=torch.float32, device=device)

    for mode in [part.strip() for part in args.modes.split(",") if part.strip()]:
        plan = None
        if mode == "zero":
            plan = torch.zeros_like(teacher_t)
        elif mode == "oracle":
            plan = teacher_t
        elif mode != "predicted":
            raise SystemExit("unknown plan mode: " + mode)
        heads, states = model.generate(
            torch.tensor(crop[None], dtype=torch.float32, device=device),
            torch.tensor([[float(difficulty)]], device=device),
            bars=len(bar_slots), meter=schedule.meter_of_bar(first),
            band=config.get("band", 16), enc_band=config.get("enc_band", 64),
            bar_slots=bar_slots, temperature=args.temperature, seed=args.seed,
            window_plan=plan, style=style, style_mask=mask,
        )
        result = count_metrics(from_ids(heads, states), bar_slots, first, schedule)
        print(mode, result, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

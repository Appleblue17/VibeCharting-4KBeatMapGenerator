#!/usr/bin/env python3
"""Plan-target row control (v4a.4 step 2).

The plan head predicts an absolute rows/bar profile. The decoder still drifts, so this script
adjusts the POS-vs-BAR logit globally (the D2 knob) until the generated row count matches the
plan's row target. Writes the uncontrolled (b0) and controlled charts for the star audit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import numpy as np
import torch

from vc4k.audio import log_mel_for_song
from vc4k.dataset import PLAN_ROWS_SCALE, bar_slot_spans, crop_mel
from vc4k.model import load_state
from vc4k.osu import load
from vc4k.osu_writer import notes_to_hitobject_lines, replace_hitobjects, strip_online_ids
from vc4k.samples import find_audio, parse_stem_strides, read_difficulty
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import R, decode_notes, first_bar_of, from_ids, HEAD_BAR
from vc4k.train import build_model, resolve_device


def build(ckpt_path: str, device: str):
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    config = checkpoint.get("config", {})
    state = checkpoint["state_dict"]
    model = build_model(
        d_model=config.get("d_model", 64), nhead=4,
        enc_layers=config.get("layers", 2), dec_layers=config.get("layers", 2),
        conv_stride=config.get("conv_stride", 4),
        stem_strides=parse_stem_strides(config.get("stem_strides")),
        dropout=0.0,
        max_bars=state["bar_pos.weight"].shape[0],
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
    )
    load_state(model, state)
    model.to(device).eval()
    return model, config


def write_chart(source: Path, out: Path, notes, schedule) -> None:
    text = strip_online_ids(replace_hitobjects(
        source.read_text(encoding="utf-8-sig"), notes_to_hitobject_lines(notes, schedule)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--songs", required=True)
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = build(args.ckpt, device)
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)
    width = model.plan_window_bars
    print("ckpt {}  window {}".format(args.ckpt, width), flush=True)

    for song in [s.strip() for s in args.songs.split(",") if s.strip()]:
        folder = Path(args.data_root) / song
        osu_path = sorted(folder.glob("*.osu"))[0]
        beatmap = load(osu_path)
        schedule = TimingSchedule.from_beatmap(beatmap)
        cached = Path(args.cache) / (folder.name + ".npy")
        mel = np.load(cached) if cached.exists() else log_mel_for_song(find_audio(folder), schedule)[0]
        difficulty = read_difficulty(folder)
        diff_t = torch.tensor([[float(difficulty)]], device=device)
        first = first_bar_of(beatmap, schedule)
        last_bar = max(first, schedule.bar_and_beat((len(mel) - 1) / R)[0])
        bar_slots = bar_slot_spans(schedule, first, last_bar)
        crop = crop_mel(mel, schedule, first, last_bar - first + 1)
        crop_t = torch.tensor(crop[None], dtype=torch.float32, device=device)
        meter = schedule.meter_of_bar(first)
        with torch.no_grad():
            memory = model.encode(crop_t, diff_t, enc_band=enc_band, meter=meter, bar_slots=bar_slots)
            plan = model.predict_plan(memory, bar_slots)
        bars = torch.tensor(
            [min(width, len(bar_slots) - i * width) for i in range(plan.shape[1])],
            dtype=torch.float32, device=device).clamp_min(1.0)
        target_rows = int(round(float(
            (torch.expm1(PLAN_ROWS_SCALE * plan[0, :, 0].clamp(min=-0.5, max=2.5)) * bars).sum())))

        def measure(bias: float):
            with torch.no_grad():
                heads, states = model.generate(
                    crop_t, diff_t, bars=len(bar_slots), meter=meter, band=band,
                    enc_band=enc_band, bar_slots=bar_slots, temperature=1.0, top_k=0, seed=0,
                    max_hold_beats=32.0, guard_report=[], plan=plan, struct_bias=bias)
            notes = list(decode_notes(from_ids(heads, states), schedule, first_bar=first))
            rows = sum(1 for head in heads if head != HEAD_BAR)
            print("  {:22s} bias {:+.3f} -> {:5d} rows / {:5d} notes (target rows {})".format(
                song, bias, rows, len(notes), target_rows), flush=True)
            return rows, len(notes), notes

        rows0, notes0, notes_b0 = measure(0.0)
        write_chart(osu_path, Path(args.out_root) / "b0" / song / "pred.osu", notes_b0, schedule)
        best_bias, best_rows, best_notes, best_notes_list = (0.0, rows0, notes0, notes_b0)
        direction = 1.0 if rows0 < target_rows else -1.0
        points = [(0.0, rows0)]
        crossed = False
        for magnitude in (0.75, 2.0, 4.0):
            bias = direction * magnitude
            rows, notes, notes_list = measure(bias)
            points.append((bias, rows))
            if abs(rows - target_rows) < abs(best_rows - target_rows):
                best_bias, best_rows, best_notes, best_notes_list = bias, rows, notes, notes_list
            if (rows0 < target_rows and rows >= target_rows) or (rows0 > target_rows and rows <= target_rows):
                crossed = True
                break
        if crossed:
            low, high = points[-2], points[-1]
            for _ in range(2):
                mid = (low[0] + high[0]) / 2.0
                rows, notes, notes_list = measure(mid)
                if abs(rows - target_rows) < abs(best_rows - target_rows):
                    best_bias, best_rows, best_notes, best_notes_list = mid, rows, notes, notes_list
                if (rows < target_rows) == (low[1] < target_rows):
                    low = (mid, rows)
                else:
                    high = (mid, rows)
                if abs(rows - target_rows) <= max(2, 0.01 * target_rows):
                    break
        write_chart(osu_path, Path(args.out_root) / "final" / song / "pred.osu",
                    best_notes_list, schedule)
        print("  RESULT {:22s} target rows {:5d} | b0 {:5d} rows/{:5d} notes | bias {:+.3f} -> {:5d} rows/{:5d} notes".format(
            song, target_rows, rows0, notes0, best_bias, best_rows, best_notes), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Oracle count control (v4a.3 D2).

Probe only: for each song, decode with a global POS bias, adapt the bias until the generated note
count is close to the human count, then write both the unbiased and count-matched charts. The
stars of the two charts are compared by audit_compare, which answers whether forcing the count
moves the difficulty toward the human chart.

The bias is a constant added to the POS logit at every decode step (positive -> more rows/notes).
Search: one decode at 0, one at +/-0.15 in the needed direction, then secant iterations in
log(count) vs bias, at most four decodes per song.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import numpy as np
import torch

from vc4k.audio import log_mel_for_song
from vc4k.dataset import bar_slot_spans, crop_mel
from vc4k.model import load_state
from vc4k.osu import load
from vc4k.osu_writer import notes_to_hitobject_lines, replace_hitobjects, strip_online_ids
from vc4k.samples import find_audio, parse_stem_strides, read_difficulty
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import R, decode_notes, first_bar_of, from_ids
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
        plan_global_context=config.get("plan_global_context", False),
    )
    load_state(model, state)
    model.to(device).eval()
    return model, config


def write_chart(source: Path, out: Path, notes, schedule, version: str) -> None:
    text = replace_hitobjects(
        source.read_text(encoding="utf-8-sig"), notes_to_hitobject_lines(notes, schedule))
    text = strip_online_ids(text)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--songs", required=True)
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--plan-mode", default="predicted", choices=("predicted", "zero", "oracle"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = build(args.ckpt, device)
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)
    out_root = Path(args.out_root)
    print("ckpt {}  plan {}  device {}".format(
        args.ckpt, model.plan_window_bars, device), flush=True)

    for song in [item.strip() for item in args.songs.split(",") if item.strip()]:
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
        target = len(beatmap.hit_objects)

        with torch.no_grad():
            memory = model.encode(crop_t, diff_t, enc_band=enc_band,
                                  meter=schedule.meter_of_bar(first), bar_slots=bar_slots)
            plan = model.predict_plan(memory, bar_slots) if model.plan_window_bars > 0 else None

        def decode(bias: float):
            with torch.no_grad():
                heads, states = model.generate(
                    crop_t, diff_t, bars=len(bar_slots), meter=schedule.meter_of_bar(first),
                    band=band, enc_band=enc_band, bar_slots=bar_slots,
                    temperature=1.0, top_k=0, seed=0, max_hold_beats=32.0,
                    guard_report=[], plan=plan if args.plan_mode == "predicted" else None,
                    struct_bias=bias,
                )
            return list(decode_notes(from_ids(heads, states), schedule, first_bar=first))

        def measure(bias: float):
            notes = decode(bias)
            print("  {:22s} bias {:+.3f} -> {:5d} notes (target {})".format(
                song, bias, len(notes), target), flush=True)
            return len(notes), notes

        n0, notes0 = measure(0.0)
        write_chart(osu_path, out_root / "b0" / song / "pred.osu", notes0, schedule, "d2 b0")
        if n0 == target:
            write_chart(osu_path, out_root / "final" / song / "pred.osu", notes0, schedule, "d2 final")
            print("  {} already at target".format(song), flush=True)
            continue
        # The bias is weak at small magnitudes (the row rate is a rare-event probability), so the
        # search escalates until the count crosses the target, then bisects between the two
        # bracketing biases. At most six decodes: 0, three escalations, two bisections.
        direction = 1.0 if n0 < target else -1.0
        points = [(0.0, n0)]
        best_bias, best_notes, best_n = (0.0, notes0, n0)
        crossed = False
        for magnitude in (0.75, 2.0, 4.0):
            bias = direction * magnitude
            n_next, notes_next = measure(bias)
            points.append((bias, n_next))
            if abs(n_next - target) < abs(best_n - target):
                best_bias, best_notes, best_n = bias, notes_next, n_next
            if (n0 < target and n_next >= target) or (n0 > target and n_next <= target):
                crossed = True
                break
        if crossed:
            low, high = points[-2], points[-1]
            for _ in range(2):
                mid = (low[0] + high[0]) / 2.0
                n_next, notes_next = measure(mid)
                if abs(n_next - target) < abs(best_n - target):
                    best_bias, best_notes, best_n = mid, notes_next, n_next
                if (n_next < target) == (low[1] < target):
                    low = (mid, n_next)
                else:
                    high = (mid, n_next)
                if abs(n_next - target) / target < 0.02:
                    break

        write_chart(osu_path, out_root / "final" / song / "pred.osu", best_notes, schedule, "d2 final")
        print("  RESULT {:22s} target {:5d} | b0 {:5d} | final bias {:+.3f} -> {:5d} ({:+.1f}%)".format(
            song, target, n0, best_bias, best_n, 100.0 * (best_n - target) / target), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

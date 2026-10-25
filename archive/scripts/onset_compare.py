#!/usr/bin/env python3
"""Score checkpoints under the event metric and the row-onset metric.

Inference only, no training. Each checkpoint is decoded greedy and at the requested temperatures on
the same validation charts, then scored two ways:

  event-F1  - evaluate.py: the set of (bar, pos, column, kind) events against one reference chart.
  onset-F1  - vc4k.rhythm: only the grid slots where any row occurs, columns and kind ignored. It
              reports precision (over-prediction), recall (under-generation) and the raw count ratio.

Each checkpoint is evaluated on the training window recorded in its config (old checkpoints predate
the --window flag, so they default to the note span).

Usage:
    .venv/bin/python scripts/onset_compare.py baseline=data/vc4k/out/schema_fixed.pt latest=data/vc4k/hpc_out/obj_debug2.pt
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from vc4k.audio import log_mel_for_song
from vc4k.dataset import whole_song_example
from vc4k.evaluate import merge_reports, evaluate_tokens
from vc4k.osu import load
from vc4k.rhythm import merge_onset_reports, onset_report, onset_slots
from vc4k.samples import (
    find_charts,
    parse_stem_strides,
    read_difficulty,
    select_charts,
    set_key,
)
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE, from_ids
from vc4k.model import load_state
from vc4k.train import build_model


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    state = checkpoint["state_dict"]
    head_mode = "single" if "head_out.weight" in state else "factored"
    state_head = "joint" if "state_joint_out.weight" in state else "independent"
    model = build_model(
        d_model=config.get("d_model", 160), nhead=4,
        enc_layers=config.get("layers", 3), dec_layers=config.get("layers", 3),
        conv_stride=config.get("conv_stride", 8),
        stem_strides=parse_stem_strides(config.get("stem_strides")),
        dropout=0.0, attention=config.get("attention", "banded"),
        max_bars=state["bar_pos.weight"].shape[0],
        max_audio_tokens=(state["enc_pos.weight"].shape[0] if "enc_pos.weight" in state
                          else config.get("max_audio_tokens", 16384)),
        max_tokens=(state["dec_pos.weight"].shape[0] if "dec_pos.weight" in state
                    else config.get("max_tokens", 16384)),
        difficulty_in_decoder=config.get("difficulty_in_decoder", True),
        head_mode=head_mode,
        state_head=state_head,
        use_summaries=config.get("use_summaries", True),
        time_embed=config.get("time_embed", "dec_bar_pos.weight" in state),
        model_version=config.get("model_version", "v1"),
        cross_band=config.get("cross_band", 32),
        rope=config.get("rope", False),
        plan_window_bars=config.get("plan_window_bars", 0),
        plan_inject=config.get("plan_inject", "hidden"),
    )
    load_state(model, state)
    model.eval()
    # Checkpoints after the --window flag record it; the call site can also force one, because the
    # two older runs (schema_fixed, formal) predate both the flag and the audio-span fix.
    window = config.get("window", "audio")
    weights = {name: checkpoint.get(name) for name in
               ("struct_weight", "pos_weight", "state_weight")}
    return model, config, window, head_mode, weights


def val_folders(
    width, limit, seed, *,
    min_difficulty=None, max_difficulty=None, top_n=None, rank_by="popularity",
):
    """The same held-out charts a training run uses, so acceptance is never contaminated.

    The training CLI applies select_charts before shuffling and holding out every fifth
    beatmapset, so this repeats that order exactly: without it a --top-n filter would leave most
    of the corpus (including the report's charts) inside the training set.
    """
    charts = find_charts(Path("data/vc4k/samples"))
    charts = select_charts(
        charts, min_difficulty=min_difficulty, max_difficulty=max_difficulty,
        top_n=top_n, rank_by=rank_by,
    )
    random.Random(seed).shuffle(charts)
    charts = charts[:limit]
    sets = sorted({set_key(folder) for folder, _, _ in charts})
    val = {key for index, key in enumerate(sets) if index % 5 == 4}
    candidates = [folder for folder, _, _ in charts if set_key(folder) in val]
    # One chart per beatmapset, sampled across the shuffled val list, so a small run covers several
    # songs instead of four difficulties of the same one.
    seen, diverse = set(), []
    for folder in candidates:
        key = set_key(folder)
        if key not in seen:
            seen.add(key)
            diverse.append(folder)
    step = max(1, len(diverse) // max(1, width))
    return sorted(diverse[::step])[:width]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="name=path pairs")
    parser.add_argument("--charts", type=int, default=4)
    parser.add_argument("--temperatures", default="0,1.0")
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-difficulty", type=float, default=None)
    parser.add_argument("--max-difficulty", type=float, default=None)
    parser.add_argument("--top-n", type=int, default=None,
                        help="must match the training run so the held-out split is identical")
    parser.add_argument("--rank-by", default="popularity",
                        choices=("popularity", "playcount", "favourite_count", "rating"))
    parser.add_argument("--band", type=int, default=16)
    parser.add_argument("--enc-band", type=int, default=64)
    parser.add_argument("--logit-adjust", action="store_true",
                        help="sample from softmax(logits - log w) using the weights stored in the "
                             "checkpoint, so a weighted-trained position head samples from P(y|x)")
    args = parser.parse_args()

    temperatures = [float(v) for v in args.temperatures.split(",") if v.strip()]
    folders = val_folders(
        args.charts, args.limit, args.seed, min_difficulty=args.min_difficulty,
        max_difficulty=args.max_difficulty, top_n=args.top_n, rank_by=args.rank_by,
    )
    print("charts:", ", ".join(folder.name for folder in folders), flush=True)

    prepared = []
    for folder in folders:
        osu = sorted(folder.glob("*.osu"))[0]
        audio = sorted(f for f in folder.iterdir()
                       if f.suffix.lower() in (".mp3", ".ogg", ".wav", ".flac"))[0]
        beatmap = load(osu)
        schedule = TimingSchedule.from_beatmap(beatmap)
        mel, _ = log_mel_for_song(audio, schedule)
        difficulty = read_difficulty(folder)
        examples = {
            window: whole_song_example(beatmap, schedule, mel, difficulty=difficulty,
                                       window=window)
            for window in ("audio", "notes")
        }
        prepared.append(examples)
        print("  prepared", folder.name, flush=True)

    for spec in args.checkpoints:
        parts = spec.split("=")
        if len(parts) == 2:
            name, path = parts
            forced_window = None
        elif len(parts) == 3:
            name, path, forced_window = parts
        else:
            raise SystemExit("checkpoint must be name=path or name=path=window, got " + spec)
        model, config, window, head, weights = load_model(path)
        if forced_window:
            window = forced_window
        print("\n{}  {}  window={}  head={}  charts={}".format(
            name, path, window, head, len(prepared)), flush=True)
        print("   {:>5s}  {:>9s}  {:>9s}  {:>9s}  {:>9s}  {:>13s}".format(
            "T", "event-F1", "onset-F1", "onset-P", "onset-R", "rows gen/ref"))
        for temperature in temperatures:
            event_reports, onset_reports = [], []
            for examples in prepared:
                example = examples[window]
                mel_t = torch.tensor(example.mel[None], dtype=torch.float32)
                difficulty = torch.tensor([[example.difficulty]])
                reference = from_ids(example.head_ids, example.state_ids)
                heads, states = model.generate(
                    mel_t, difficulty, bars=example.n_bars, meter=example.meter,
                    band=args.band, enc_band=args.enc_band, bar_slots=example.bar_slots,
                    temperature=temperature, seed=args.seed,
                    struct_weight=weights["struct_weight"], pos_weight=weights["pos_weight"],
                    state_weight=weights["state_weight"], logit_adjust=args.logit_adjust,
                )
                tokens = from_ids(heads, states)
                event_reports.append(evaluate_tokens(tokens, reference))
                onset_reports.append(onset_report(
                    onset_slots(tokens, example.bar_slots),
                    onset_slots(reference, example.bar_slots),
                ))
            events = merge_reports(event_reports)
            onsets = merge_onset_reports(onset_reports)
            print("   {:>5.2f}  {:>9.4f}  {:>9.4f}  {:>9.4f}  {:>9.4f}  {:>6d}/{:<6d}".format(
                temperature, events.overall, onsets["f1"], onsets["precision"],
                onsets["recall"], onsets["predicted"], onsets["reference"]), flush=True)
        del model
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

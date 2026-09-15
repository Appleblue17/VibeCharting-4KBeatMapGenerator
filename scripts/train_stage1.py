#!/usr/bin/env python3
"""Train the Stage 1 model on a folder of charts (multi-song smoke / first pass).

Builds bar-crop examples from every chart under --data, trains with the banded attention mask,
reports train/val loss, greedily decodes a few validation examples, and saves a checkpoint.

Mel frames are cached under --cache so re-runs are fast.

Usage:
    python scripts/train_stage1.py --data data/goct_samples --steps 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from vc4k.audio import log_mel_for_song
from vc4k.dataset import examples_for_chart, whole_song_example
from vc4k.evaluate import evaluate_tokens, format_report, merge_reports
from vc4k.osu import load
from vc4k.timing import TimingSchedule, has_sane_timing
from vc4k.tokenizer import from_ids
from vc4k.train import build_model, mean_loss, train_steps

AUDIO_EXT = (".mp3", ".ogg", ".opus", ".wav", ".flac")


def find_charts(root: Path):
    charts = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        osu = sorted(folder.glob("*.osu"))
        audio = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in AUDIO_EXT]
        if osu and audio:
            charts.append((folder, osu[0], audio[0]))
    return charts


def set_key(folder: Path) -> str:
    """Beatmapset id; charts of one song share audio, so they must not straddle the split."""
    return folder.name.split("_", 1)[0]


def difficulty_of(folder: Path) -> float:
    meta = folder / "meta.json"
    if meta.exists():
        try:
            return float(json.loads(meta.read_text()).get("difficultyrating") or 0.0)
        except (json.JSONDecodeError, ValueError):
            return 0.0
    return 0.0


def mel_for(folder: Path, audio: Path, schedule, cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (folder.name + ".npy")
    if path.exists():
        return np.load(path)
    mel, _ = log_mel_for_song(audio, schedule)
    np.save(path, mel)
    return mel


def evaluate_examples(model, examples, args, count: int | None = None) -> None:
    """Greedily decode validation examples and report per-example and corpus micro-F1."""
    count = max(1, min(count or args.eval_examples, len(examples)))
    reports = []
    for index, example in enumerate(examples[:count]):
        heads, states = model.generate(
            torch.tensor(example.mel[None], dtype=torch.float32),
            torch.tensor([[example.difficulty]]),
            max_steps=len(example.head_ids) + 8,
            meter=example.meter,
            band=args.band,
            enc_band=args.enc_band,
            bar_slots=example.bar_slots,
        )
        report = evaluate_tokens(
            from_ids(heads, states), from_ids(example.head_ids, example.state_ids)
        )
        reports.append(report)
        print("  eval {:2d}/{}  F1 {:.4f}  (pred {} / ref {})".format(
            index + 1, count, report.overall, report.n_predicted, report.n_reference))
    merged = merge_reports(reports)
    print("mean per-example F1 {:.4f}".format(sum(r.overall for r in reports) / len(reports)))
    print(format_report(merged))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/goct_samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--out", default="data/vc4k/out/stage1.pt")
    parser.add_argument("--n-bars", type=int, default=2)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--band", type=int, default=16)
    parser.add_argument("--enc-band", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hf-only", action="store_true",
                        help="keep only numeric-named folders (the HF-derived charts)")
    parser.add_argument("--eval-examples", type=int, default=1,
                        help="validation examples to greedily decode after training")
    parser.add_argument("--eval-only", action="store_true",
                        help="load --out and only run validation decoding (no training)")
    parser.add_argument("--whole-song", action="store_true",
                        help="train on one whole-chart sequence per song instead of bar crops")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    charts = [c for c in find_charts(Path(args.data)) if c[1].stat().st_size > 0]
    if args.hf_only:
        charts = [c for c in charts if c[0].name[:1].isdigit()]
    if not charts:
        print("no charts found under", args.data)
        return 1

    # Hold out whole beatmapsets so the same audio never appears in train and validation.
    sets = sorted({set_key(folder) for folder, _, _ in charts})
    val_sets = {key for index, key in enumerate(sets) if index % 5 == 4}

    train_examples, val_examples, val_charts = [], [], []
    for index, (folder, osu_path, audio) in enumerate(charts):
        beatmap = load(osu_path)
        if not beatmap.is_mania or beatmap.keycount != 4 or not beatmap.hit_objects:
            continue
        try:
            schedule = TimingSchedule.from_beatmap(beatmap)
            if not has_sane_timing(schedule):
                print("  skipping {}: pathological timing".format(folder.name))
                continue
            started = time.time()
            mel = mel_for(folder, audio, schedule, Path(args.cache))
            if args.whole_song:
                examples = [whole_song_example(
                    beatmap, schedule, mel, difficulty=difficulty_of(folder)
                )]
            else:
                examples = examples_for_chart(
                    beatmap, schedule, mel, n_bars=args.n_bars, difficulty=difficulty_of(folder)
                )
        except Exception as error:
            print("  skipping {}: {}".format(folder.name, str(error)[:120]))
            continue
        is_val = set_key(folder) in val_sets
        (val_examples if is_val else train_examples).extend(examples)
        if is_val:
            val_charts.append((folder, beatmap, schedule, examples))
        print("  {:24s} {:3d} bars -> {:3d} examples  ({:.1f}s)".format(
            folder.name, sum(item.n_bars for item in examples), len(examples),
            time.time() - started))

    print("train examples {}  val examples {}  ({} held-out songs)".format(
        len(train_examples), len(val_examples), len(val_sets)))
    if args.eval_only:
        checkpoint = torch.load(args.out, map_location="cpu")
        config = checkpoint.get("config", {})
        state = checkpoint["state_dict"]
        model = build_model(
            d_model=config.get("d_model", args.d_model),
            nhead=4,
            enc_layers=config.get("layers", args.layers),
            dec_layers=config.get("layers", args.layers),
            max_audio_tokens=state["enc_pos.weight"].shape[0],
            max_tokens=state["dec_pos.weight"].shape[0],
        )
        print("parameters", sum(p.numel() for p in model.parameters()))
        model.load_state_dict(state)
        print("loaded", args.out)
    else:
        model = build_model(d_model=args.d_model, nhead=4, enc_layers=args.layers,
                            dec_layers=args.layers)
        print("parameters", sum(p.numel() for p in model.parameters()))
        before = mean_loss(model, val_examples, band=args.band, enc_band=args.enc_band)
        history = train_steps(
            model, train_examples, steps=args.steps, lr=args.lr,
            band=args.band, enc_band=args.enc_band, seed=args.seed,
        )
        after = mean_loss(model, val_examples, band=args.band, enc_band=args.enc_band)
        print("train loss first {:.4f} last {:.4f} | val loss {:.4f} -> {:.4f}".format(
            history[0], history[-1], before, after))

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": vars(args)}, out)
        print("saved", out)

    if val_examples:
        evaluate_examples(model, val_examples, args, count=args.eval_examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

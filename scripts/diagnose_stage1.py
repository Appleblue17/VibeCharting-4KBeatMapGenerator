#!/usr/bin/env python3
"""Diagnose a Stage 1 checkpoint: teacher-forced accuracy vs free-running decode.

Rebuilds the *exact* validation split of scripts/train_stage1.py (same --data/--cache/--limit/
--seed and the same set_key %5==4 rule) and, for the first --examples held-out charts, reports:

  * teacher-forced next-token head accuracy, overall and per BAR/POS/EOS target class;
  * on POS targets, how often the exact position is predicted (vs +/-1, +/-2 grid steps);
  * "oracle-argmax" F1: the F1 of the per-step argmax fed the *true* prefix, i.e. the best the
    one-step predictions can express without compounding decode errors;
  * free-running greedy F1 from model.generate();
  * the subdivision histogram of predicted vs reference events, to expose whether off-grid
    subdivisions (16th/24th/32nd) are ever produced.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/diagnose_stage1.py \
        --out data/vc4k/out/first.pt --data data/vc4k/samples --cache data/vc4k/mel \
        --limit 5000 --seed 0 --examples 8 --conv-stride 8 --max-enc-tokens 12288
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vc4k.audio import log_mel_for_song
from vc4k.dataset import whole_song_example
from vc4k.evaluate import events, evaluate_tokens, format_report, merge_reports, subdivision_of
from vc4k.model import STATE_CLASSES
from vc4k.osu import load
from vc4k.samples import find_charts, parse_stem_strides, read_difficulty, set_key
from vc4k.timing import TimingSchedule, has_sane_timing
from vc4k.tokenizer import HEAD_POS_BASE, R, from_ids
from vc4k.train import build_model, resolve_device

HEAD_EOS = 1


def mel_for(folder: Path, audio: Path, schedule, cache: Path):
    path = cache / (folder.name + ".npy")
    if path.exists():
        return np.load(path)
    mel, _ = log_mel_for_song(audio, schedule)
    np.save(path, mel)
    return mel


def build_val_examples(args):
    """Reproduce scripts/train_stage1.py's split and return its first N val examples."""
    charts = [c for c in find_charts(Path(args.data)) if c[1].stat().st_size > 0]
    if args.limit is not None:
        random.Random(args.seed).shuffle(charts)
        charts = charts[: args.limit]
    sets = sorted({set_key(folder) for folder, _, _ in charts})
    val_sets = {key for index, key in enumerate(sets) if index % 5 == 4}
    found = []
    for folder, osu_path, audio in charts:
        if set_key(folder) not in val_sets:
            continue
        beatmap = load(osu_path)
        if not beatmap.is_mania or beatmap.keycount != 4 or not beatmap.hit_objects:
            continue
        try:
            schedule = TimingSchedule.from_beatmap(beatmap)
            if not has_sane_timing(schedule):
                continue
            mel = mel_for(folder, audio, schedule, Path(args.cache))
            if not args.crop and len(mel) // args.conv_stride > args.max_enc_tokens:
                continue
            example = whole_song_example(
                beatmap, schedule, mel, difficulty=read_difficulty(folder)
            )
        except Exception as error:  # noqa: BLE001 - mirror the trainer's skip-on-error
            print("  skipping {}: {}".format(folder.name, str(error)[:120]))
            continue
        found.append(example)
        if len(found) >= args.examples:
            break
    return found, len(val_sets)


def load_model(args):
    checkpoint = torch.load(args.out, map_location="cpu")
    config = checkpoint.get("config", {})
    state = checkpoint["state_dict"]
    model = build_model(
        d_model=config.get("d_model", args.d_model),
        nhead=4,
        enc_layers=config.get("layers", args.layers),
        dec_layers=config.get("layers", args.layers),
        conv_stride=config.get("conv_stride", args.conv_stride),
        stem_strides=parse_stem_strides(config.get("stem_strides")),
        dropout=0.0,
        attention=args.attention,
        max_bars=state["bar_pos.weight"].shape[0],
        max_audio_tokens=state["enc_pos.weight"].shape[0],
        max_tokens=state["dec_pos.weight"].shape[0],
    )
    model.load_state_dict(state)
    model.to(args.device)
    model.eval()
    args.band = config.get("band", args.band)
    args.enc_band = config.get("enc_band", args.enc_band)
    print("checkpoint", args.out, "| step", checkpoint.get("step"),
          "| params", sum(p.numel() for p in model.parameters()),
          "| device", args.device, "| band", args.band, "| enc_band", args.enc_band)
    return model


def diagnose_example(model, example, args):
    mel = torch.tensor(example.mel[None], dtype=torch.float32, device=args.device)
    difficulty = torch.tensor([[example.difficulty]], device=args.device)
    heads = torch.tensor(example.head_ids, device=args.device)
    states = torch.tensor(example.state_ids, device=args.device)

    with torch.no_grad():
        head_logits, state_logits = model(
            mel, heads[:-1][None], states[:-1][None], difficulty,
            band=args.band, enc_band=args.enc_band, meter=example.meter,
            bar_slots=example.bar_slots,
        )
    logits = head_logits[0]
    state_logits = state_logits[0]
    if state_logits.dim() == 2:
        state_logits = state_logits.reshape(len(logits), 4, STATE_CLASSES)
    target_head = heads[1:]
    target_state = states[1:]

    pred_head = logits.argmax(-1)
    pred_state = state_logits.argmax(-1)

    accuracy = float((pred_head == target_head).float().mean())
    by_class = {}
    for name, mask in (
        ("BAR", target_head == 0),
        ("EOS", target_head == HEAD_EOS),
        ("POS", target_head >= HEAD_POS_BASE),
    ):
        by_class[name] = (float((pred_head[mask] == target_head[mask]).float().mean())
                          if bool(mask.any()) else float("nan"), int(mask.sum()))

    pos_mask = target_head >= HEAD_POS_BASE
    position = None
    if bool(pos_mask.any()):
        target_pos = (target_head[pos_mask] - HEAD_POS_BASE).float()
        source_pos = (pred_head[pos_mask] - HEAD_POS_BASE).float()
        delta = (source_pos - target_pos).abs()
        position = (
            int(pos_mask.sum()),
            float((delta == 0).float().mean()),
            float((delta <= 1).float().mean()),
            float((delta <= 2).float().mean()),
        )

    state_accuracy = None
    if bool(pos_mask.any()):
        state_accuracy = float(
            (pred_state[pos_mask] == target_state[pos_mask]).float().mean()
        )
        per_key = [float((pred_state[pos_mask][:, key] == target_state[pos_mask][:, key])
                         .float().mean()) for key in range(4)]

    # Oracle-argmax F1: argmax fed the true prefix. Prepend the true first token so the
    # sequence aligns with the reference (otherwise the leading BAR is missing and every bar
    # index shifts by one).
    tf_pred = from_ids(
        [int(example.head_ids[0])] + pred_head.tolist(),
        [tuple(int(v) for v in example.state_ids[0])]
        + [tuple(int(v) for v in row) for row in pred_state.tolist()],
    )
    tf_ref = from_ids(
        target_head.tolist(),
        [tuple(int(v) for v in row) for row in target_state.tolist()],
    )
    tf_report = evaluate_tokens(tf_pred, tf_ref)

    # Free-running greedy decode.
    generated_heads, generated_states = model.generate(
        mel, difficulty, max_steps=len(example.head_ids) + 8, meter=example.meter,
        band=args.band, enc_band=args.enc_band, bar_slots=example.bar_slots,
        max_bars=example.n_bars,
    )
    greedy_pred = from_ids(generated_heads, generated_states)
    reference = from_ids(example.head_ids, example.state_ids)
    greedy_report = evaluate_tokens(greedy_pred, reference)

    return {
        "accuracy": accuracy,
        "by_class": by_class,
        "position": position,
        "state_accuracy": state_accuracy,
        "per_key": per_key if position else None,
        "tf_report": tf_report,
        "greedy_report": greedy_report,
        "tf_pred": tf_pred,
        "greedy_pred": greedy_pred,
        "reference": reference,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--out", default="data/vc4k/out/first.pt")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--conv-stride", type=int, default=8)
    parser.add_argument("--stem-strides", default="1,2,2,2")
    parser.add_argument("--max-enc-tokens", type=int, default=12288)
    parser.add_argument("--band", type=int, default=16)
    parser.add_argument("--enc-band", type=int, default=64)
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--n-bars", type=int, default=2)
    parser.add_argument("--attention", default="banded", choices=("banded", "dense"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    strides = parse_stem_strides(args.stem_strides)
    if strides:
        args.conv_stride = 1
        for stride in strides:
            args.conv_stride *= stride

    examples, n_val_sets = build_val_examples(args)
    print("held-out songs in split:", n_val_sets, "| decoding", len(examples), "examples")
    if not examples:
        print("no validation examples found")
        return 1

    model = load_model(args)

    accuracies, tf_reports, greedy_reports = [], [], []
    class_accuracies = {"BAR": [], "EOS": [], "POS": []}
    position_totals = [0, 0.0, 0.0, 0.0]
    state_accuracies, per_key_totals = [], [0.0, 0.0, 0.0, 0.0]
    predicted_subdiv = Counter()
    reference_subdiv = Counter()

    for index, example in enumerate(examples):
        result = diagnose_example(model, example, args)
        accuracies.append(result["accuracy"])
        for name in class_accuracies:
            value, _ = result["by_class"][name]
            if value == value:  # skip NaN
                class_accuracies[name].append(value)
        if result["position"]:
            n, exact, within1, within2 = result["position"]
            position_totals[0] += n
            position_totals[1] += exact * n
            position_totals[2] += within1 * n
            position_totals[3] += within2 * n
        if result["state_accuracy"] is not None:
            state_accuracies.append(result["state_accuracy"])
            for key in range(4):
                per_key_totals[key] += result["per_key"][key]
        tf_reports.append(result["tf_report"])
        greedy_reports.append(result["greedy_report"])
        for _, pos, _, _ in events(result["greedy_pred"]):
            predicted_subdiv[subdivision_of(pos)] += 1
        for _, pos, _, _ in events(result["reference"]):
            reference_subdiv[subdivision_of(pos)] += 1

        print("  [{:2d}/{}] bars {:3d} | tf acc {:.4f} | tf-F1 {:.4f} | greedy-F1 {:.4f} "
              "(pred {} / ref {})".format(
                  index + 1, len(examples), example.n_bars, result["accuracy"],
                  result["tf_report"].overall, result["greedy_report"].overall,
                  result["greedy_report"].n_predicted, result["greedy_report"].n_reference))

    print()
    print("=== teacher-forced next-token head accuracy ===")
    print("  overall           {:.4f}".format(sum(accuracies) / len(accuracies)))
    for name in ("BAR", "EOS", "POS"):
        values = class_accuracies[name]
        if values:
            print("  {:<6s}           {:.4f}  (n={})".format(
                name, sum(values) / len(values), position_totals[0] if name == "POS" else ""))
    if position_totals[0]:
        n = position_totals[0]
        print("  POS exact         {:.4f}".format(position_totals[1] / n))
        print("  POS within +/-1   {:.4f}".format(position_totals[2] / n))
        print("  POS within +/-2   {:.4f}".format(position_totals[3] / n))
    if state_accuracies:
        print("  POS state accuracy {:.4f}".format(sum(state_accuracies) / len(state_accuracies)))

    print()
    print("=== oracle-argmax F1 (true prefix; upper bound of one-step predictions) ===")
    print(format_report(merge_reports(tf_reports)))
    print()
    print("=== free-running greedy F1 ===")
    print(format_report(merge_reports(greedy_reports)))
    print()
    print("=== events per subdivision: predicted vs reference ===")
    for label in sorted(set(predicted_subdiv) | set(reference_subdiv)):
        print("  {:<12s} pred {:6d}   ref {:6d}".format(
            label, predicted_subdiv[label], reference_subdiv[label]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

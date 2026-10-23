#!/usr/bin/env python3
"""Diagnose a Stage 1 checkpoint: teacher-forced accuracy vs free-running decode.

Rebuilds the *exact* split of scripts/train_stage1.py (same --data/--cache/--limit/--seed and the
same set_key %5==4 rule) and reports, for the first --examples charts of a split:

  * teacher-forced next-token head accuracy, overall and per BAR/POS target class;
  * on POS targets: mean probability and top-5 rank of the true position, split into on-grid vs
    off-grid (off the quarter grid, pos % 12 != 0) - this separates "the head collapsed onto the
    majority positions" from "the model cannot represent off-grid onsets";
  * the probability mass the head puts on off-grid vs on-grid POS tokens;
  * on POS target rows: non-none state recall/precision per key;
  * oracle-argmax F1 (argmax fed the true prefix) vs free-running greedy F1;
  * the subdivision histogram of predicted vs reference events.

Run both splits to compare fit (train) against generalization (val).

Usage:
    PYTHONPATH=src .venv/bin/python scripts/diagnose_stage1.py \
        --out data/vc4k/out/first.pt --data data/vc4k/samples --cache data/vc4k/mel \
        --limit 5000 --seed 0 --examples 8 --split both --device cuda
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
from vc4k.samples import (
    RANK_BY,
    find_charts,
    parse_stem_strides,
    read_difficulty,
    select_charts,
    set_key,
)
from vc4k.timing import TimingSchedule, has_sane_timing
from vc4k.rhythm import merge_onset_reports, onset_report, onset_slots
from vc4k.tokenizer import BAR, HEAD_POS_BASE, NONE, POS, R, from_ids
from vc4k.model import load_state
from vc4k.train import build_model, resolve_device

# An 8th note is pos % 24 == 0 (48 positions/beat: quarter=0, 8th=24). Anything else is 16th or
# finer. (An earlier pos % 6 rule was wrong: it counted 16th notes 12 and 36 as coarse.)
OFF_GRID_STRIDE = 24


def mel_for(folder: Path, audio: Path, schedule, cache: Path):
    path = cache / (folder.name + ".npy")
    if path.exists():
        return np.load(path)
    mel, _ = log_mel_for_song(audio, schedule)
    np.save(path, mel)
    return mel


def build_examples(args, split: str, count: int):
    """Reproduce scripts/train_stage1.py's split and return its first N examples of one split."""
    charts = [c for c in find_charts(Path(args.data)) if c[1].stat().st_size > 0]
    excluded = {s.strip() for s in str(getattr(args, "exclude_sets", "") or "").split(",")
                if s.strip()}
    if excluded:
        charts = [c for c in charts if set_key(c[0]) not in excluded]
    # Mirror train_stage1's selection so a filtered run's diagnostic lands on its own held-out split.
    charts = select_charts(
        charts, min_difficulty=getattr(args, "min_difficulty", None),
        max_difficulty=getattr(args, "max_difficulty", None),
        top_n=getattr(args, "top_n", None), rank_by=getattr(args, "rank_by", "popularity"),
    )
    if args.limit is not None:
        random.Random(args.seed).shuffle(charts)
        charts = charts[: args.limit]
    sets = sorted({set_key(folder) for folder, _, _ in charts})
    val_sets = {key for index, key in enumerate(sets) if index % 5 == 4}
    found = []
    for folder, osu_path, audio in charts:
        is_val = set_key(folder) in val_sets
        if (split == "val") != is_val:
            continue
        if args.cached_only and not (Path(args.cache) / (folder.name + ".npy")).exists():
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
                beatmap, schedule, mel, difficulty=read_difficulty(folder),
                window=args.window,
            )
            if len(example.head_ids) - 1 > args.max_tokens:
                continue
        except Exception as error:  # noqa: BLE001 - mirror the trainer's skip-on-error
            print("  skipping {}: {}".format(folder.name, str(error)[:120]))
            continue
        found.append(example)
        if len(found) >= count:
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
    )
    load_state(model, state)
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
        struct_logits, pos_logits, state_logits = model(
            mel, heads[:-1][None], states[:-1][None], difficulty,
            band=args.band, enc_band=args.enc_band, meter=example.meter,
            bar_slots=example.bar_slots,
        )
        # Recombine the factored head into the joint distribution over [BAR, POS_p] so every
        # downstream metric keeps its previous meaning.
        logits = model.head_log_probs(struct_logits, pos_logits)[0]
        if getattr(model, "state_head", "independent") == "joint":
            state_logits = model.state_marginal_logits(state_logits)[0]
        else:
            state_logits = state_logits[0]
            if state_logits.dim() == 2:
                state_logits = state_logits.reshape(len(logits), 4, STATE_CLASSES)
        probabilities = torch.softmax(logits.float(), dim=-1)
        target_head = heads[1:]
        target_state = states[1:]
        pred_head = logits.argmax(-1)
        pred_state = state_logits.argmax(-1)

        accuracy = float((pred_head == target_head).float().mean())
        by_class = {}
        for name, mask in (
            ("BAR", target_head == 0),
            ("POS", target_head >= HEAD_POS_BASE),
        ):
            by_class[name] = (float((pred_head[mask] == target_head[mask]).float().mean())
                              if bool(mask.any()) else float("nan"))

        # Confusion over the structural classes: predicting BAR on a POS target is a premature
        # "advance to the next bar", the row-level analogue of a bad stop.
        target_class = (target_head >= HEAD_POS_BASE).long()
        pred_class = (pred_head >= HEAD_POS_BASE).long()
        confusion = [
            [int(((target_class == t) & (pred_class == p)).sum()) for p in range(2)]
            for t in range(2)
        ]

        pos_tokens = target_head >= HEAD_POS_BASE
        vocab = probabilities.shape[-1]
        pos_ids = torch.arange(HEAD_POS_BASE, vocab, device=probabilities.device)
        off_ids = pos_ids[((pos_ids - HEAD_POS_BASE) % OFF_GRID_STRIDE) != 0]
        position = None
        state = None
        if bool(pos_tokens.any()):
            rows = pos_tokens.nonzero(as_tuple=True)[0]
            true_pos = target_head[pos_tokens] - HEAD_POS_BASE
            true_prob = probabilities[rows, target_head[pos_tokens]]
            pos_probs = probabilities[rows][:, HEAD_POS_BASE:]
            top5 = pos_probs.topk(min(5, pos_probs.shape[-1]), dim=-1).indices
            in_top5 = (top5 == true_pos[:, None]).any(-1)
            on_grid = (true_pos % OFF_GRID_STRIDE) == 0
            off_grid = ~on_grid
            correct = pred_head[pos_tokens] == target_head[pos_tokens]
            is_16th = ((true_pos % 12) == 0) & ((true_pos % 24) != 0)
            position = dict(
                n=int(pos_tokens.sum()), n_off=int(off_grid.sum()),
                top1_on=float(correct[on_grid].float().mean()) if bool(on_grid.any()) else float("nan"),
                top1_off=float(correct[off_grid].float().mean()) if bool(off_grid.any()) else float("nan"),
                top1_16=float(correct[is_16th].float().mean()) if bool(is_16th.any()) else float("nan"),
                p_on=float(true_prob[on_grid].mean()) if bool(on_grid.any()) else float("nan"),
                p_off=float(true_prob[off_grid].mean()) if bool(off_grid.any()) else float("nan"),
                top5_on=float(in_top5[on_grid].float().mean()) if bool(on_grid.any()) else float("nan"),
                top5_off=float(in_top5[off_grid].float().mean()) if bool(off_grid.any()) else float("nan"),
                mass_off=float(probabilities[rows][:, off_ids].sum(-1).mean()),
                pred_is_pos=float((pred_head[pos_tokens] >= HEAD_POS_BASE).float().mean()),
            )
            true_state = target_state[pos_tokens]
            pred_state_pos = pred_state[pos_tokens]
            true_nn = true_state != 0
            pred_nn = pred_state_pos != 0
            tp = int((true_nn & pred_nn).sum())
            fp = int((~true_nn & pred_nn).sum())
            fn = int((true_nn & ~pred_nn).sum())
            # Per-row note counts: does the state head drop notes inside a true POS row?
            true_per_row = (target_state[pos_tokens] != 0).sum(-1).float()
            pred_per_row = (pred_state_pos != 0).sum(-1).float()
            state = dict(
                tp=tp, fp=fp, fn=fn, rows=int(pos_tokens.sum()),
                true_nn=float(true_per_row.sum()), pred_nn=float(pred_per_row.sum()),
            )

    tf_pred = from_ids(
        [int(example.head_ids[0])] + pred_head.tolist(),
        [tuple(int(v) for v in example.state_ids[0])]
        + [tuple(int(v) for v in row) for row in pred_state.tolist()],
    )
    reference = from_ids(example.head_ids, example.state_ids)
    tf_report = evaluate_tokens(tf_pred, reference)

    generated_heads, generated_states = model.generate(
        mel, difficulty, bars=example.n_bars, meter=example.meter,
        band=args.band, enc_band=args.enc_band, bar_slots=example.bar_slots,
    )
    greedy_pred = from_ids(generated_heads, generated_states)
    greedy_report = evaluate_tokens(greedy_pred, reference)
    greedy_onset = onset_report(
        onset_slots(greedy_pred, example.bar_slots),
        onset_slots(reference, example.bar_slots),
    )
    greedy_onset_tol = onset_report(
        onset_slots(greedy_pred, example.bar_slots),
        onset_slots(reference, example.bar_slots),
        tolerance=1,
    )

    generated_ids = [int(h) for h in generated_heads]
    reference_ids = [int(h) for h in example.head_ids]
    generation = dict(
        n_generated=len(generated_ids),
        n_reference=len(reference_ids),
        bars_generated=sum(1 for h in generated_ids if h == 0),
        bars_reference=sum(1 for h in reference_ids if h == 0),
    )

    def rows_per_bar(ids):
        counts, current = [], 0
        for value in ids:
            value = int(value)
            if value == 0:                       # BAR closes the previous bar
                if counts or current:
                    counts.append(current)
                current = 0
            elif value >= 1:                     # POS row
                current += 1
        if current:
            counts.append(current)
        return counts

    return {
        "accuracy": accuracy, "by_class": by_class, "position": position, "state": state,
        "confusion": confusion,
        "gen_rows": rows_per_bar(generated_ids), "ref_rows": rows_per_bar(reference_ids),
        "tf_report": tf_report, "greedy_report": greedy_report,
        "greedy_onset": greedy_onset, "greedy_onset_tol": greedy_onset_tol,
        "greedy_pred": greedy_pred, "reference": reference, "generation": generation,
    }


def run_split(model, args, split: str):
    examples, n_val_sets = build_examples(args, split, args.examples)
    print("\n########## split={}  decoding {} charts ({} held-out songs in split) ##########".format(
        split, len(examples), n_val_sets))
    if not examples:
        print("no examples found")
        return
    accuracies, tf_reports, greedy_reports = [], [], []
    greedy_onsets, greedy_onsets_tol = [], []
    class_accuracies = {"BAR": [], "POS": []}
    position_sum = Counter()
    position_count = Counter()
    position_rows = 0
    position_off = 0
    state_total = Counter()
    confusion_total = [[0, 0], [0, 0]]
    gen_rows_hist = Counter()
    ref_rows_hist = Counter()
    generation_total = Counter()
    predicted_subdiv = Counter()
    reference_subdiv = Counter()
    for index, example in enumerate(examples):
        result = diagnose_example(model, example, args)
        accuracies.append(result["accuracy"])
        for name in class_accuracies:
            value = result["by_class"][name]
            if value == value:
                class_accuracies[name].append(value)
        if result["position"]:
            position = result["position"]
            position_rows += position["n"]
            position_off += position["n_off"]
            for key, value in position.items():
                if value == value:  # skip NaN so one off-grid-free chart cannot poison the sum
                    position_sum[key] += value
                    position_count[key] += 1
        if result["state"]:
            state_total.update(result["state"])
        for t in range(2):
            for p in range(2):
                confusion_total[t][p] += result["confusion"][t][p]
        gen_rows_hist.update(result["gen_rows"])
        ref_rows_hist.update(result["ref_rows"])
        generation_total.update(result["generation"])
        tf_reports.append(result["tf_report"])
        greedy_reports.append(result["greedy_report"])
        greedy_onsets.append(result["greedy_onset"])
        greedy_onsets_tol.append(result["greedy_onset_tol"])
        for _, pos, _, _ in events(result["greedy_pred"]):
            predicted_subdiv[subdivision_of(pos)] += 1
        for _, pos, _, _ in events(result["reference"]):
            reference_subdiv[subdivision_of(pos)] += 1
        print("  [{:2d}/{}] bars {:3d} | tf acc {:.4f} | tf-F1 {:.4f} | greedy-F1 {:.4f} "
              "(pred {} / ref {})".format(
                  index + 1, len(examples), example.n_bars, result["accuracy"],
                  result["tf_report"].overall, result["greedy_report"].overall,
                  result["greedy_report"].n_predicted, result["greedy_report"].n_reference))

    print("\n--- teacher-forced next-token head accuracy ---")
    print("  overall            {:.4f}".format(sum(accuracies) / len(accuracies)))
    for name in ("BAR", "POS"):
        values = class_accuracies[name]
        if values:
            print("  {:<5s}              {:.4f}".format(name, sum(values) / len(values)))
        else:
            print("  {:<5s}              n/a".format(name))

    if position_count:
        def average(key):
            return position_sum[key] / position_count[key] if position_count[key] else float("nan")
        print("\n--- position head on POS target rows ---")
        print("  POS target rows    {}   (off 8th grid, i.e. 16th+: {} = {:.1f}%)".format(
            position_rows, position_off, 100 * position_off / position_rows))
        print("  top-1 exact pos    coarse(<=8th) {:.4f}   fine(16th+) {:.4f}   16th {:.4f}".format(
            average("top1_on"), average("top1_off"), average("top1_16")))
        print("  mean P(true pos)   coarse(<=8th) {:.4f}   fine(16th+) {:.4f}".format(
            average("p_on"), average("p_off")))
        print("  true pos in top-5  coarse(<=8th) {:.4f}   fine(16th+) {:.4f}".format(
            average("top5_on"), average("top5_off")))
        print("  prob mass on fine POS tokens      {:.4f}".format(average("mass_off")))
        print("  argmax is a POS token             {:.4f}".format(average("pred_is_pos")))
    if state_total:
        tp, fp, fn = state_total["tp"], state_total["fp"], state_total["fn"]
        print("\n--- state head on POS rows (non-none per key) ---")
        print("  recall {:.4f}   precision {:.4f}   (tp {} fp {} fn {})".format(
            tp / (tp + fn) if tp + fn else float("nan"),
            tp / (tp + fp) if tp + fp else float("nan"), tp, fp, fn))
        rows = state_total["rows"] or 1
        print("  non-none cells/row true {:.2f}   predicted {:.2f}".format(
            state_total["true_nn"] / rows, state_total["pred_nn"] / rows))

    if generation_total:
        print("\n--- generation length / termination ---")
        print("  head tokens generated {} vs reference {}  ({:.0%})".format(
            generation_total["n_generated"], generation_total["n_reference"],
            generation_total["n_generated"] / generation_total["n_reference"]))
        print("  BAR tokens generated   {} vs reference {}  ({:.0%})".format(
            generation_total["bars_generated"], generation_total["bars_reference"],
            generation_total["bars_generated"] / generation_total["bars_reference"]))

    names = ("BAR", "POS")
    print("\n--- structural head confusion (rows = target, cols = predicted) ---")
    print("  {:>10s}  {:>10s}  {:>10s}".format("target\\pred", *names))
    for t in range(2):
        total = sum(confusion_total[t]) or 1
        print("  {:>10s}  ".format(names[t]) + "  ".join(
            "{:>8.1f}%".format(100 * confusion_total[t][p] / total) for p in range(2)))
    print("  -> on POS targets, predicted BAR (premature advance): {:.2f}%".format(
        100 * confusion_total[1][0] / max(1, sum(confusion_total[1]))))
    print("  -> on BAR targets, predicted POS (failed to advance):  {:.2f}%".format(
        100 * confusion_total[0][1] / max(1, sum(confusion_total[0]))))
    print("  -> on BAR targets, predicted BAR (correct):            {:.2f}%".format(
        100 * confusion_total[0][0] / max(1, sum(confusion_total[0]))))
    print("  -> on POS targets, predicted some POS (not structural):{:.2f}%".format(
        100 * confusion_total[1][1] / max(1, sum(confusion_total[1]))))

    print("\n--- rows per bar: reference vs generated (exact) ---")
    print("  {:>6s}  {:>10s}  {:>10s}".format("value", "reference", "generated"))
    top = max([0] + list(ref_rows_hist) + list(gen_rows_hist))
    for value in range(0, min(top, 20) + 1):
        print("  {:>6d}  {:>10d}  {:>10d}".format(
            value, ref_rows_hist.get(value, 0), gen_rows_hist.get(value, 0)))
    if top > 20:
        print("  {:>6s}  {:>10d}  {:>10d}".format(
            ">20",
            sum(v for k, v in ref_rows_hist.items() if k > 20),
            sum(v for k, v in gen_rows_hist.items() if k > 20)))
    print("  distinct generated row counts: {}".format(sorted(gen_rows_hist)))
    ref_mean = (sum(k * v for k, v in ref_rows_hist.items())
                / max(1, sum(ref_rows_hist.values())))
    gen_mean = (sum(k * v for k, v in gen_rows_hist.items())
                / max(1, sum(gen_rows_hist.values())))
    print("  mean rows/bar: reference {:.2f}   generated {:.2f}".format(ref_mean, gen_mean))
    print("  empty bars: reference {}   generated {}".format(
        ref_rows_hist.get(0, 0), gen_rows_hist.get(0, 0)))

    onset = merge_onset_reports(greedy_onsets)
    onset_tol = merge_onset_reports(greedy_onsets_tol)
    print("\n--- row-onset metrics, greedy vs reference (columns and key kind ignored) ---")
    print("  onset precision {:.4f}  recall {:.4f}  F1 {:.4f}   rows generated/reference {} / {}  (ratio {:.2f})".format(
        onset["precision"], onset["recall"], onset["f1"],
        onset["predicted"], onset["reference"], onset["count_ratio"]))
    print("  onset F1 within 1 slot (1/48 beat): {:.4f}".format(onset_tol["f1"]))

    print("\n--- oracle-argmax F1 (true prefix) ---")
    print(format_report(merge_reports(tf_reports)))
    print("\n--- fixed-length greedy F1 ({} bars) ---".format(
        examples[0].n_bars if examples else "n"))
    print(format_report(merge_reports(greedy_reports)))
    if args.temperature_sweep:
        temperature_sweep(model, examples, args)
    if args.difficulty_sweep:
        difficulty_sweep(model, examples, args)

    print("\n--- events per subdivision: predicted vs reference ---")
    for label in sorted(set(predicted_subdiv) | set(reference_subdiv)):
        print("  {:<12s} predicted {:6d}   ref {:6d}".format(
            label, predicted_subdiv[label], reference_subdiv[label]))


def temperature_sweep(model, examples, args):
    """Sample each chart at several temperatures: does decoding change the output distribution?"""
    values = [float(v) for v in args.temperature_sweep.split(",") if v.strip()]
    references = [from_ids(e.head_ids, e.state_ids) for e in examples]
    reference_events = [events(r) for r in references]
    total_reference = sum(len(e) for e in reference_events)
    fine_reference = sum(
        1 for e in reference_events for _, pos, _, _ in e
        if subdivision_of(pos) not in ("quarter", "8th")
    )
    print("\n--- temperature sweep ({} charts, top_k={}) ---".format(len(examples), args.top_k))
    print("  reference: {:.1f} events/chart, fine(16th+) {:.1f}%".format(
        total_reference / len(examples), 100 * fine_reference / max(1, total_reference)))
    print("  {:>5s}  {:>9s}  {:>12s}  {:>11s}  {:>10s}  {:>11s}  {:>9s}  {:>9s}  {:>9s}".format(
        "T", "micro-F1", "events/chart", "fine(16th+)", "cells/row", "rows/chart",
        "onset P", "onset R", "onset F1"))
    for value in values:
        reports = []
        onset_reports = []
        total_events = 0
        fine_events = 0
        cells = 0
        rows = 0
        for example, reference in zip(examples, references):
            mel = torch.tensor(example.mel[None], dtype=torch.float32, device=args.device)
            difficulty = torch.tensor([[example.difficulty]], device=args.device)
            heads, states = model.generate(
                mel, difficulty, bars=example.n_bars, meter=example.meter,
                band=args.band, enc_band=args.enc_band, bar_slots=example.bar_slots,
                temperature=value, top_k=args.top_k, seed=args.seed,
            )
            tokens = from_ids(heads, states)
            reports.append(evaluate_tokens(tokens, reference))
            onset_reports.append(onset_report(
                onset_slots(tokens, example.bar_slots),
                onset_slots(reference, example.bar_slots),
            ))
            for token in tokens:
                if token.kind == POS:
                    count = sum(1 for state in token.states if state != NONE)
                    rows += 1
                    cells += count
                    total_events += count
                    if subdivision_of(token.pos) not in ("quarter", "8th"):
                        fine_events += count
        merged = merge_reports(reports)
        merged_onset = merge_onset_reports(onset_reports)
        print("  {:>5.2f}  {:>9.4f}  {:>12.1f}  {:>10.1f}%  {:>10.2f}  {:>9.2f}  {:>9.4f}  {:>9.4f}  {:>9.4f}".format(
            value, merged.overall, total_events / len(examples),
            100 * fine_events / max(1, total_events), cells / max(1, rows),
            rows / len(examples), merged_onset["precision"], merged_onset["recall"],
            merged_onset["f1"]))


def difficulty_sweep(model, examples, args):
    """Generate each chart under forced difficulty values: does the model use the conditioning?

    Samples at --sweep-temperature: under greedy the decoder ignores the audio and falls back on a
    fixed template, so a greedy sweep mostly measures that template.
    """
    values = [float(v) for v in args.difficulty_sweep.split(",") if v.strip()]
    print("\n--- difficulty conditioning sweep ({} charts, T={}) ---".format(
        len(examples), args.sweep_temperature))
    print("  {:>10s}  {:>8s}  {:>12s}  {:>10s}".format(
        "difficulty", "events", "events/chart", "fine(16th+)"))
    for value in values:
        total = 0
        fine = 0
        for example in examples:
            mel = torch.tensor(example.mel[None], dtype=torch.float32, device=args.device)
            difficulty = torch.tensor([[value]], device=args.device)
            heads, states = model.generate(
                mel, difficulty, bars=example.n_bars, meter=example.meter,
                band=args.band, enc_band=args.enc_band, bar_slots=example.bar_slots,
                temperature=args.sweep_temperature, top_k=args.top_k, seed=args.seed,
            )
            for _, pos, _, _ in events(from_ids(heads, states)):
                total += 1
                if subdivision_of(pos) not in ("quarter", "8th"):
                    fine += 1
        print("  {:>10.1f}  {:>8d}  {:>12.1f}  {:>9.1f}%".format(
            value, total, total / max(1, len(examples)), 100 * fine / max(1, total)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--window", default="audio", choices=("audio", "notes"),
                        help="must match the checkpoint's training window")
    parser.add_argument("--out", default="data/vc4k/out/first.pt")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-difficulty", type=float, default=None)
    parser.add_argument("--max-difficulty", type=float, default=None)
    parser.add_argument("--top-n", type=int, default=None,
                        help="must match the training run so the diagnostic uses its held-out split")
    parser.add_argument("--rank-by", default="popularity", choices=RANK_BY)
    parser.add_argument("--exclude-sets", default="",
                        help="must match the training run: beatmapset ids held out of training")
    parser.add_argument("--cached-only", action="store_true",
                        help="mirror the trainer: skip charts whose mel is not cached")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--split", default="val", choices=("val", "train", "both"))
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--conv-stride", type=int, default=8)
    parser.add_argument("--stem-strides", default="1,2,2,2")
    parser.add_argument("--max-enc-tokens", type=int, default=12288)
    parser.add_argument("--max-tokens", type=int, default=16384,
                        help="dec_pos rows: skip a whole song whose row count would exceed it")
    parser.add_argument("--band", type=int, default=16)
    parser.add_argument("--enc-band", type=int, default=64)
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--n-bars", type=int, default=2)
    parser.add_argument("--temperature-sweep", default="",
                        help="comma-separated sampling temperatures to compare against greedy, e.g. 0,0.8,1.0")
    parser.add_argument("--top-k", type=int, default=0, help="restrict sampling to the top k tokens")
    parser.add_argument("--sweep-temperature", type=float, default=1.0,
                        help="sampling temperature for --difficulty-sweep (greedy there is a template)")
    parser.add_argument("--difficulty-sweep", default="",
                        help="comma-separated difficulty overrides to test conditioning, e.g. 1,3,5,7")
    parser.add_argument("--attention", default="banded", choices=("banded", "dense"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    strides = parse_stem_strides(args.stem_strides)
    if strides:
        args.conv_stride = 1
        for stride in strides:
            args.conv_stride *= stride

    model = load_model(args)
    splits = ("val", "train") if args.split == "both" else (args.split,)
    for split in splits:
        run_split(model, args, split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

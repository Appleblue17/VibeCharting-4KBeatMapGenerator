#!/usr/bin/env python3
"""Train the Stage 1 model on a folder of charts.

Whole-song by default: one sequence per chart, every row with its true prefix. Pass --crop to
train on fixed --n-bars windows instead (faster, but each row loses earlier context).

Mel frames are cached under --cache. Loss is logged as JSONL next to --out, checkpoints are written
every --save-every steps, and --resume continues from an existing checkpoint.

Usage:
    .venv/bin/python scripts/train_stage1.py --data data/vc4k/samples --steps 300
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from vc4k.audio import log_mel_for_song
from vc4k.config import apply_config
from vc4k.dataset import examples_for_chart, whole_song_example
from vc4k.evaluate import evaluate_tokens, format_report, merge_reports, subdivision_of
from vc4k.rhythm import merge_onset_reports, onset_report, onset_slots
from vc4k.osu import load
from vc4k.timing import TimingSchedule, has_sane_timing
from vc4k.model import STATE_CLASSES, stack_depth, warm_start_state, zero_init_layers
from vc4k.tokenizer import HEAD_POS_BASE, from_ids
from vc4k.samples import (
    RANK_BY,
    find_charts,
    parse_stem_strides,
    read_difficulty,
    select_charts,
    set_key,
)
from vc4k.model import init_joint_head_from_independent, load_state
from vc4k.train import build_model, class_weights, mean_loss, resolve_device, train_steps


def mel_for(folder: Path, audio: Path, schedule, cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (folder.name + ".npy")
    if path.exists():
        return np.load(path)
    mel, _ = log_mel_for_song(audio, schedule)
    np.save(path, mel)
    return mel


def compute_class_weights(model, examples, args):
    """Inverse-frequency weights for the factored position head and the state head.

    The position head is weighted at the **subdivision** level: every position with the same
    position-within-beat shares one weight. That rebalances the rhythmic vocabulary -
    quarter/8th/16th/24th/32nd/triplet - instead of spreading mass over 769 mostly-empty raw
    positions, which is what produced 48th/64th/128th rows against a reference of 0 (ISSUE-RECORD
    ISS-08). The structural head is left **unweighted** on purpose: weighting it is exactly what
    made the single BAR class lose to the up-weighted POS classes.

    Returns (struct_weight, pos_weight, state_weight); each is None when its --*-weighting is
    "none". struct_weight is always None today and is returned only for a uniform call signature.
    """
    power = {"none": None, "sqrt": 0.5, "inv": 1.0}
    if power[args.head_weighting] is None and power[args.state_weighting] is None:
        return None, None, None
    struct_counts = torch.zeros(2)
    pos_counts = torch.zeros(model.max_pos)
    state_counts = torch.zeros(STATE_CLASSES)
    for example in examples:
        heads = torch.tensor(example.head_ids[1:], dtype=torch.long)
        if heads.numel():
            is_pos = heads >= HEAD_POS_BASE
            struct_counts[1] += float(is_pos.sum())
            struct_counts[0] += float((~is_pos).sum())
            pos_counts += torch.bincount(
                heads[is_pos] - HEAD_POS_BASE, minlength=model.max_pos
            ).float()
        states = torch.tensor(example.state_ids[1:], dtype=torch.long)
        position = heads >= HEAD_POS_BASE
        if bool(position.any()):
            state_counts += torch.bincount(
                states[position].reshape(-1), minlength=STATE_CLASSES
            ).float()
    pos_weight = state_weight = None
    if power[args.head_weighting] is not None:
        subdivisions = [subdivision_of(pos) for pos in range(model.max_pos)]
        names = sorted(set(subdivisions))
        per_subdivision = torch.tensor([
            sum(float(pos_counts[pos]) for pos in range(model.max_pos)
                if subdivisions[pos] == name)
            for name in names
        ])
        weights = class_weights(per_subdivision, power[args.head_weighting], args.max_weight)
        index = {name: i for i, name in enumerate(names)}
        pos_weight = torch.tensor(
            [float(weights[index[subdivisions[pos]]]) for pos in range(model.max_pos)],
            device=args.device,
        )
        print("structural split: BAR {:.0f} POS {:.0f} (structural head left unweighted)".format(
            struct_counts[0], struct_counts[1]))
        print("pos weights by subdivision:", " ".join(
            "{}={:.3f}".format(name, float(weights[index[name]]))
            for name in names if name in ("quarter", "8th", "16th", "24th", "32nd",
                                         "triplet-8th", "48th")))
    if power[args.state_weighting] is not None:
        state_weight = class_weights(
            state_counts, power[args.state_weighting], args.max_weight
        ).to(args.device)
        print("state weights (none,tap,head,body,tail):",
              " ".join("{:.3f}".format(value) for value in state_weight.tolist()))
    return None, pos_weight, state_weight


def difficulty_sample_weights(examples, rate: float, knee: float) -> torch.Tensor:
    """Per-chart sampling weights that decay exponentially above a difficulty knee.

    The hard tail of the corpus is pattern-dense (more chords, many more jacks; see
    scripts/pattern_report.py), and a debug ablation showed that tail bleeding into low-target
    generation even though the model follows the music. Downweighting it while keeping it in the
    data keeps high-difficulty capability without teaching 2-star charts 5-star patterns.
    """
    weights = [math.exp(-rate * max(0.0, example.difficulty - knee)) for example in examples]
    tensor = torch.tensor(weights, dtype=torch.float32)
    return tensor / tensor.sum()


def save_checkpoint(
    path: Path, model, optimizer, step: int, config: dict,
    struct_weight=None, pos_weight=None, state_weight=None,
) -> None:
    """Write a checkpoint, including the class weights the decoder needs for logit adjustment.

    Storing the weights lets generate.py --logit-adjust undo the weighted-CE reweighting factor by
    factor: softmax(struct_logits - log w_struct) and softmax(pos_logits - log w_pos) recover the
    data distribution (docs/ISSUE-RECORD.md, appendix).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": config,
    }
    if struct_weight is not None:
        payload["struct_weight"] = struct_weight.detach().cpu()
    if pos_weight is not None:
        payload["pos_weight"] = pos_weight.detach().cpu()
    if state_weight is not None:
        payload["state_weight"] = state_weight.detach().cpu()
    torch.save(payload, temporary)
    temporary.replace(path)


def snapshot_path(path: Path, step: int) -> Path:
    """Step-numbered sibling of --out, so a run can keep every saved checkpoint (--snapshot-every)."""
    return path.with_name("{}_step{:06d}{}".format(path.stem, step, path.suffix))


def evaluate_examples(model, examples, args, count: int | None = None) -> None:
    """Decode validation examples at every --eval-temperatures value and report both metrics.

    Decoding samples by default: the chart target is multimodal, so greedy argmax follows the
    marginal and collapses onto a coarse-grid template (docs/DEVELOPMENT-LOG.md). Both metrics are
    printed because they disagree (ISSUE-RECORD ISS-21): the event metric keys (bar, pos, column,
    kind) against one reference chart, while the row-onset metric compares only the grid slots where
    rows occur. Temperature 0 (greedy) stays in the sweep so the collapse remains visible.
    """
    count = max(1, min(count or args.eval_examples, len(examples)))
    temperatures = getattr(args, "eval_temperatures", None) or [args.eval_temperature]
    for temperature in temperatures:
        print("  eval decode: temperature {} top_k {} bars=chart seed {}".format(
            temperature, args.eval_top_k, args.eval_seed))
        reports, onsets = [], []
        for index, example in enumerate(examples[:count]):
            heads, states = model.generate(
                torch.tensor(example.mel[None], dtype=torch.float32, device=args.device),
                torch.tensor([[example.difficulty]], device=args.device),
                bars=example.n_bars,
                meter=example.meter,
                band=args.band,
                enc_band=args.enc_band,
                bar_slots=example.bar_slots,
                temperature=temperature,
                top_k=args.eval_top_k,
                seed=args.eval_seed,
            )
            tokens = from_ids(heads, states)
            reference = from_ids(example.head_ids, example.state_ids)
            report = evaluate_tokens(tokens, reference)
            reports.append(report)
            onsets.append(onset_report(
                onset_slots(tokens, example.bar_slots),
                onset_slots(reference, example.bar_slots),
            ))
            print("  eval {:2d}/{}  T {:.2f}  event F1 {:.4f}  onset F1 {:.4f}  (pred {} / ref {})".format(
                index + 1, count, temperature, report.overall, onsets[-1]["f1"],
                report.n_predicted, report.n_reference))
        merged = merge_reports(reports)
        merged_onsets = merge_onset_reports(onsets)
        print("T {:.2f}  mean per-example event F1 {:.4f}".format(
            temperature, sum(r.overall for r in reports) / len(reports)))
        print(format_report(merged))
        print("T {:.2f}  onset F1 {:.4f}  precision {:.4f}  recall {:.4f}  rows {}/{}".format(
            temperature, merged_onsets["f1"], merged_onsets["precision"], merged_onsets["recall"],
            merged_onsets["predicted"], merged_onsets["reference"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None,
                        help="TOML file of defaults (configs/*.toml); explicit CLI flags override it")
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
    parser.add_argument("--conv-stride", type=int, default=8,
                        help="legacy stem downsample when --stem-strides is empty")
    parser.add_argument("--stem-strides", default="1,2,2,2",
                        help="comma-separated ConvNeXt-style stem strides (e.g. 1,2,2,2 or 4,2,2); "
                             "empty string keeps the legacy single-stride stem")
    parser.add_argument("--attention", default="banded", choices=("banded", "dense"),
                        help="banded scores only the allowed keys (default); dense uses the full "
                             "T x T mask as a reference path")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-audio-tokens", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-bars", type=int, default=1024,
                        help="bar-position table size (longest chart in the corpus is 473 bars)")
    parser.add_argument("--max-enc-tokens", type=int, default=4096,
                        help="skip whole songs whose encoder length exceeds this (memory guard)")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N charts")
    parser.add_argument("--min-difficulty", type=float, default=None,
                        help="skip charts below this dataset star rating (e.g. 1.0)")
    parser.add_argument("--max-difficulty", type=float, default=None,
                        help="skip charts above this dataset star rating (e.g. 8.0)")
    parser.add_argument("--top-n", type=int, default=None,
                        help="after the difficulty filter, keep only the N most popular charts "
                             "(ranked by --rank-by); an opt-in data-quality filter")
    parser.add_argument("--rank-by", default="popularity", choices=RANK_BY,
                        help="popularity key for --top-n (default: log-sum of downloads and likes)")
    parser.add_argument("--exclude-sets", default="",
                        help="comma-separated beatmapset ids to remove entirely, so an external "
                             "evaluation set stays unseen even when the corpus changes size")
    parser.add_argument("--cached-only", action="store_true",
                        help="skip charts whose mel is not already cached instead of generating "
                             "it, so a run uses the existing mel cache without writing more")
    parser.add_argument("--window", default="audio", choices=("audio", "notes"),
                        help="whole-song training span: 'audio' (to the end of the audio, default) or "
                             "'notes' (to the last bar with a note; ablation control only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto",
                        help="'auto' (cuda when available), 'cuda', 'cuda:1', 'cpu', ...")
    parser.add_argument("--accum", type=int, default=1,
                        help="micro-batches per optimizer step (effective batch size, no padding)")
    parser.add_argument("--amp", action="store_true", help="autocast + GradScaler on CUDA")
    parser.add_argument("--head-weighting", default="none", choices=("none", "sqrt", "inv"),
                        help="inverse-frequency weights for the head cross-entropy")
    parser.add_argument("--state-weighting", default="none", choices=("none", "sqrt", "inv"),
                        help="inverse-frequency weights for the key-state cross-entropy")
    parser.add_argument("--aux-weight", type=float, default=0.0,
                        help="weight of the per-bar density auxiliary loss (0 = off; ISSUE-RECORD ISS-15)")
    parser.add_argument("--difficulty-dropout", type=float, default=0.0,
                        help="chance of replacing the difficulty scalar with a sentinel while training (ISS-15)")
    parser.add_argument("--time-embed", action=argparse.BooleanOptionalAction, default=False,
                        help="add an absolute (bar, in-bar subdivision) embedding to every decoder "
                             "query, so cross-attention can localise the music (ISS-27)")
    parser.add_argument("--use-summaries", action=argparse.BooleanOptionalAction, default=True,
                        help="include the per-bar pooled summary tokens in the encoder memory; "
                             "--no-use-summaries runs the encoder audio-only (summary ablation)")
    parser.add_argument("--model-version", default="v1", choices=("v1", "v2"),
                        help="v1 = dense cross-attention + per-bar summaries; v2 = banded "
                             "cross-attention, audio-only encoder and a joint state head")
    parser.add_argument("--cross-band", type=int, default=32,
                        help="v2 cross-attention window: +/- this many audio tokens around the "
                             "query's own musical position")
    parser.add_argument("--rope", action=argparse.BooleanOptionalAction, default=False,
                        help="rotary position embeddings on self-attention instead of the learned "
                             "enc_pos/dec_pos tables (drops ~8.4M parameters and the length cap)")
    parser.add_argument("--align-weight", type=float, default=0.0,
                        help="weight of the supervised cross-attention alignment loss (0 = off; ISS-27)")
    parser.add_argument("--align-sigma", type=float, default=1.5,
                        help="width in audio tokens of the Gaussian alignment target (ISS-27)")
    parser.add_argument("--difficulty-reweight-rate", type=float, default=0.0,
                        help="exponentially downweight charts harder than --difficulty-reweight-knee "
                             "when sampling (0 = uniform). Counters the hard-tail pattern leak.")
    parser.add_argument("--difficulty-reweight-knee", type=float, default=4.0)
    parser.add_argument("--align-summary-mass", type=float, default=0.0,
                        help="share of the alignment target spread over the per-bar summaries; "
                             "0 keeps the historic audio-only target that zeroes their attention")
    parser.add_argument("--onset-weight", type=float, default=0.0,
                        help="weight of the output-side onset prior on the position head: the "
                             "position distribution is pulled toward the bar's positive mel flux "
                             "on top of the unchanged true-position CE (0 = off)")
    parser.add_argument("--chord-weight", type=float, default=0.0,
                        help="weight of the chord-count moment loss: each POS row's expected number "
                             "of active keys is matched to the true non-none count, damping an "
                             "over-dispersed state softmax (0 = off)")
    parser.add_argument("--jack-weight", type=float, default=0.0,
                        help="weight of the same-column repeat penalty: among POS rows closer than "
                             "1/4 beat, only repeats the chart does not itself make are penalised "
                             "(0 = off)")
    parser.add_argument("--tail-weight", type=float, default=0.0,
                        help="extra NLL on the HOLD_TAIL state at true hold ends: counters holds "
                             "that never emit a tail and stretch to the song end (0 = off)")
    parser.add_argument("--plan-window-bars", type=int, default=0,
                        help="v4a plan profile: one (rows/bar, cells/row, hold fraction) target per "
                             "N-bar window, predicted from the encoder and fed to the decoder "
                             "(0 = off)")
    parser.add_argument("--plan-weight", type=float, default=0.0,
                        help="weight of the plan-profile Huber loss (only used when "
                             "--plan-window-bars > 0)")
    parser.add_argument("--plan-teacher-steps", type=int, default=300,
                        help="steps over which the decoder's plan conditioning decays from the gold "
                             "profile to the predicted one (0 = prediction from step 0)")
    parser.add_argument("--plan-dropout", type=float, default=0.1,
                        help="chance of zeroing the plan vector for a training example, so the "
                             "audio-only path stays alive")
    parser.add_argument("--plan-match-weight", type=float, default=0.0,
                        help="weight of the moment-matching loss: expected rows/cells from the "
                             "decoder's own probabilities against the plan (0 = off)")
    parser.add_argument("--plan-level-weight", type=float, default=0.0,
                        help="weight of the chart-level plan loss: the window-weighted mean of the "
                             "predicted rows/bar and cells/row must match the chart's own means "
                             "(0 = off; needs --plan-window-bars > 0)")
    parser.add_argument("--plan-cells-weight", type=float, default=1.0,
                        help="multiplier on the per-row density term of the chart-level plan loss")
    parser.add_argument("--train-plan-only", action="store_true",
                        help="freeze everything except plan_out, so the encoder/decoder stay exactly "
                             "at the --init-from checkpoint (plan-head calibration)")
    parser.add_argument("--plan-global-context", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="concatenate the whole-song pooled memory to each window before the "
                             "plan head, so the absolute level is set with song context")
    parser.add_argument("--difficulty-in-decoder", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="also add the difficulty bias to every decoder row; "
                             "--no-difficulty-in-decoder forces the decoder to read it from memory")
    parser.add_argument("--max-weight", type=float, default=10.0,
                        help="clip for inverse-frequency class weights")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--snapshot-every", type=int, default=0,
                        help="if > 0, also keep a step-numbered checkpoint every N steps "
                             "(out_step000500.pt ...) instead of only the in-place --out")
    parser.add_argument("--val-every", type=int, default=0,
                        help="validation loss cadence (0 = only before/after)")
    parser.add_argument("--val-loss-examples", type=int, default=8)
    parser.add_argument("--eval-examples", type=int, default=1,
                        help="validation examples to decode after training")
    parser.add_argument("--eval-temperature", type=float, default=1.0,
                        help="sampling temperature when decoding for the F1 report (0 = greedy; "
                             "greedy collapses to a coarse-grid template, so it is not the default)")
    parser.add_argument("--eval-top-k", type=int, default=0,
                        help="restrict sampled eval decoding to the top-k logits (0 = all)")
    parser.add_argument("--eval-seed", type=int, default=0,
                        help="seed for sampled eval decoding, so the report is reproducible")
    parser.add_argument("--eval-temperatures", default=None,
                        help="comma-separated temperatures for the post-training report, e.g. '0,1.0' "
                             "(default: just --eval-temperature; greedy 0 keeps the collapse visible)")

    parser.add_argument("--eval-only", action="store_true",
                        help="load --out and only run validation decoding (no training)")
    parser.add_argument("--resume", action="store_true",
                        help="continue from --out (model, optimizer and step)")
    parser.add_argument("--head-mode", default="auto", choices=("auto", "factored", "single"),
                        help="output head; 'auto' adopts the checkpoint architecture when resuming "
                             "and uses the factored head for a fresh run")
    parser.add_argument("--state-head", default="auto",
                        choices=("auto", "independent", "joint"),
                        help="state head: four independent 5-way softmaxes or one 5^4-way joint "
                             "softmax; 'auto' adopts the checkpoint's head, else independent. An "
                             "explicit 'joint' with an independent --init-from warm-starts the joint "
                             "head as the product of the checkpoint's per-column marginals")
    parser.add_argument("--init-from", default=None,
                        help="initialize weights from this checkpoint but keep a fresh optimizer and "
                             "step 0 (fine-tune on a larger dataset); --head-mode=auto adopts its "
                             "architecture and --difficulty-in-decoder its setting")
    parser.add_argument("--crop", action="store_true",
                        help="train on fixed --n-bars crops (default: one whole-chart sequence)")
    preliminary, _ = parser.parse_known_args()
    if preliminary.config:
        apply_config(parser, preliminary.config)
        print("config", preliminary.config, flush=True)
    args = parser.parse_args()
    if args.plan_weight > 0.0 and args.plan_window_bars <= 0:
        parser.error("--plan-weight requires --plan-window-bars > 0 (the head would not exist)")
    if args.plan_level_weight > 0.0 and args.plan_window_bars <= 0:
        parser.error("--plan-level-weight requires --plan-window-bars > 0")
    if args.train_plan_only and args.plan_window_bars <= 0:
        parser.error("--train-plan-only requires --plan-window-bars > 0")
    if args.plan_window_bars > 0 and args.plan_weight <= 0.0 and not args.eval_only:
        print("warning: plan head enabled but plan_weight=0; the decoder gets an unsupervised "
              "predicted plan", flush=True)
    args.eval_temperatures = [
        float(value) for value in str(args.eval_temperatures or "").split(",") if value.strip()
    ]
    args.device = resolve_device(args.device)
    stem_strides = parse_stem_strides(args.stem_strides)
    if stem_strides:
        args.conv_stride = 1
        for layer_stride in stem_strides:
            args.conv_stride *= layer_stride

    torch.manual_seed(args.seed)
    charts = [c for c in find_charts(Path(args.data)) if c[1].stat().st_size > 0]
    # A fixed external evaluation set must stay unseen no matter how the corpus selection changes
    # (dropping --top-n changes which beatmapsets land in the %5==4 validation split).
    excluded = {s.strip() for s in str(args.exclude_sets or "").split(",") if s.strip()}
    if excluded:
        before = len(charts)
        charts = [c for c in charts if set_key(c[0]) not in excluded]
        print("held out {} charts from {} excluded beatmapsets".format(
            before - len(charts), len(excluded)), flush=True)
    # Data-quality selection runs before --limit: the difficulty range drops outliers, then --top-n
    # keeps the globally most popular charts. The mel cache is keyed by folder, so this only changes
    # which cached charts a run visits.
    unfiltered = len(charts)
    charts = select_charts(
        charts, min_difficulty=args.min_difficulty, max_difficulty=args.max_difficulty,
        top_n=args.top_n, rank_by=args.rank_by,
    )
    if len(charts) != unfiltered:
        print("charts {} -> {} after difficulty/popularity filter".format(unfiltered, len(charts)),
              flush=True)
    if args.limit is not None:
        # Take a deterministic random subset, not an ordering-biased prefix: folder names sort by
        # the string beatmapset id, so `charts[:limit]` is not a representative sample.
        random.Random(args.seed).shuffle(charts)
        charts = charts[: args.limit]
    if not charts:
        print("no charts found under", args.data)
        return 1

    # Hold out whole beatmapsets so the same audio never appears in train and validation.
    sets = sorted({set_key(folder) for folder, _, _ in charts})
    val_sets = {key for index, key in enumerate(sets) if index % 5 == 4}

    train_examples, val_examples = [], []
    skipped_long = 0
    skipped_rows = 0
    skipped_uncached = 0
    for folder, osu_path, audio in charts:
        if args.cached_only and not (Path(args.cache) / (folder.name + ".npy")).exists():
            skipped_uncached += 1
            continue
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
            if not args.crop and len(mel) // args.conv_stride > args.max_enc_tokens:
                skipped_long += 1
                continue
            if args.crop:
                examples = examples_for_chart(
                    beatmap, schedule, mel, n_bars=args.n_bars, difficulty=read_difficulty(folder),
                    plan_window_bars=args.plan_window_bars,
                )
            else:
                examples = [whole_song_example(
                    beatmap, schedule, mel, difficulty=read_difficulty(folder),
                    window=args.window, plan_window_bars=args.plan_window_bars,
                )]
            # dec_pos has max_tokens rows and the decoder input is head_ids[:-1], so a song whose
            # row count exceeds the table would index out of range. The audio-length filter above
            # bounds encoder memory, not rows, so check rows separately.
            kept = [item for item in examples if len(item.head_ids) - 1 <= args.max_tokens]
            skipped_rows += len(examples) - len(kept)
            examples = kept
        except Exception as error:
            print("  skipping {}: {}".format(folder.name, str(error)[:120]))
            continue
        is_val = set_key(folder) in val_sets
        (val_examples if is_val else train_examples).extend(examples)
        print("  {:24s} {:3d} bars -> {:3d} examples  ({:.1f}s)".format(
            folder.name, sum(item.n_bars for item in examples), len(examples),
            time.time() - started))

    print("train examples {}  val examples {}  ({} held-out songs, {} over length limit, "
          "{} over row limit, {} uncached)".format(
              len(train_examples), len(val_examples), len(val_sets), skipped_long,
              skipped_rows, skipped_uncached))

    # A resume must rebuild the checkpoint's architecture, not the CLI's: a single-head checkpoint
    # cannot load into the factored model, and the decoder-side difficulty flag changes semantics.
    # Peek at --out once and reuse it for the load below.
    resume_checkpoint = None
    out = Path(args.out)
    if not args.eval_only and args.resume and out.exists():
        resume_checkpoint = torch.load(out, map_location="cpu")
    # --init-from warm-starts from a checkpoint but keeps a fresh optimizer and step 0, which is
    # what fine-tuning on a larger dataset needs (unlike --resume, which continues the same run).
    init_checkpoint = None
    if (not args.eval_only and not args.resume and args.init_from
            and Path(args.init_from).exists()):
        init_checkpoint = torch.load(args.init_from, map_location="cpu")
    peek = resume_checkpoint or init_checkpoint
    head_mode = args.head_mode
    if head_mode == "auto":
        peek_state = (peek or {}).get("state_dict", {})
        head_mode = "single" if "head_out.weight" in peek_state else "factored"
    state_head = args.state_head
    if state_head == "auto":
        peek_state = (peek or {}).get("state_dict", {})
        state_head = "joint" if "state_joint_out.weight" in peek_state else "independent"
    if args.model_version == "v2":
        # v2 is the joint-head model; never resolve to an independent head for it.
        state_head = "joint"
    args.state_head = state_head
    if peek is not None:
        args.difficulty_in_decoder = bool(peek.get("config", {}).get(
            "difficulty_in_decoder", args.difficulty_in_decoder))
        # A resumed/fine-tuned checkpoint keeps the architecture it was trained with; an old
        # checkpoint has no bar/time embeddings and must not invent them (ISS-27).
        args.time_embed = bool(peek.get("config", {}).get(
            "time_embed", "dec_bar_pos.weight" in peek.get("state_dict", {})))
        if resume_checkpoint is not None:
            # A resume must rebuild the same geometry. Do not apply this to --init-from: warming a
            # RoPE model from a non-RoPE checkpoint is the whole point of --init-from.
            args.rope = bool(resume_checkpoint.get("config", {}).get("rope", args.rope))
            args.plan_window_bars = int(resume_checkpoint.get("config", {}).get(
                "plan_window_bars", args.plan_window_bars))
            args.plan_global_context = bool(resume_checkpoint.get("config", {}).get(
                "plan_global_context", args.plan_global_context))

    if args.eval_only:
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
            dropout=args.dropout,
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
            plan_global_context=config.get("plan_global_context", False),
        )
        args.band = config.get("band", args.band)
        args.enc_band = config.get("enc_band", args.enc_band)
        print("parameters", sum(p.numel() for p in model.parameters()), "device", args.device)
        load_state(model, state)
        model.to(args.device)
        print("loaded", args.out)
    else:
        model = build_model(
            d_model=args.d_model, nhead=4, enc_layers=args.layers, dec_layers=args.layers,
            conv_stride=args.conv_stride, stem_strides=stem_strides,
            dropout=args.dropout, attention=args.attention, max_bars=args.max_bars,
            max_audio_tokens=args.max_audio_tokens, max_tokens=args.max_tokens,
            difficulty_in_decoder=args.difficulty_in_decoder,
            head_mode=head_mode,
            state_head=state_head,
            use_summaries=args.use_summaries,
            time_embed=args.time_embed,
            model_version=args.model_version,
            cross_band=args.cross_band,
            rope=args.rope,
            plan_window_bars=args.plan_window_bars,
            plan_global_context=args.plan_global_context,
        )
        model.to(args.device)
        print("parameters", sum(p.numel() for p in model.parameters()), "device", args.device)

        out.parent.mkdir(parents=True, exist_ok=True)
        log_path = out.with_suffix(".log.jsonl")
        config = vars(args)
        if args.train_plan_only:
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name.startswith("plan_out"))
            trainable = [p for p in model.parameters() if p.requires_grad]
            print("plan-only: {} tensors, {} parameters".format(
                len(trainable), sum(p.numel() for p in trainable)), flush=True)
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=args.lr)
        start_step = 0
        if init_checkpoint is not None:
            init_state = init_checkpoint["state_dict"]
            init_state_head = "joint" if "state_joint_out.weight" in init_state else "independent"
            try:
                if init_state_head != state_head:
                    # Changing the state head: keep everything else and start the new head from the
                    # old one's product distribution so the fine-tune begins at the same function.
                    load_state(model, init_state, allow_state_head=True)
                    init_joint_head_from_independent(model, init_state)
                else:
                    load_state(model, init_state)
            except RuntimeError:
                # A deliberate architecture change (RoPE drops the position tables, depth grows)
                # cannot satisfy the strict load. Copy every tensor that still lines up, then make
                # the newly added layers exact identity blocks so step 0 equals the warm function.
                report = warm_start_state(model, init_state)
                old_layers = stack_depth(init_state, "enc")
                zero_init_layers(model.enc, old_layers)
                zero_init_layers(model.dec, old_layers)
                if init_state_head != state_head:
                    init_joint_head_from_independent(model, init_state)
                if not report["loaded"]:
                    raise RuntimeError("warm start loaded no tensors from " + args.init_from)
                print("warm start: loaded", report["loaded"], "tensors;",
                      "new", len(report["new"]), "skipped", len(report["skipped"]),
                      "; layers", old_layers, ".. zero-initialised")
            print("initialized from", args.init_from, "head_mode", head_mode,
                  "state_head", state_head, "(fresh optimizer, step 0)")
        if resume_checkpoint is not None:
            load_state(model, resume_checkpoint["state_dict"])
            if "optimizer" in resume_checkpoint:
                optimizer.load_state_dict(resume_checkpoint["optimizer"])
            start_step = resume_checkpoint.get("step", 0)
            print("resumed from", out, "at step", start_step, "head_mode", head_mode)
        else:
            log_path.write_text("", encoding="utf-8")

        validation = val_examples[: args.val_loss_examples]
        began = time.time()

        def on_step(step, total, head, state, opt, parts=None):
            parts = parts or {}
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(
                    {"step": step, "loss": total, "head": head, "state": state,
                     "plan": parts.get("plan", 0.0), "windows": parts.get("windows", 0),
                     "match": parts.get("match", 0.0)}
                ) + "\n")
            if step == start_step + 1 or step % args.log_every == 0:
                extra = ""
                if args.plan_weight > 0.0:
                    extra = "  plan {:.4f}".format(parts.get("plan", 0.0))
                if args.plan_match_weight > 0.0:
                    extra += "  match {:.4f}".format(parts.get("match", 0.0))
                if args.plan_level_weight > 0.0:
                    extra += "  level {:.4f}".format(parts.get("level", 0.0))
                print("  step {:6d}  loss {:.4f}  head {:.4f}  state {:.4f}{}  ({:.0f}s)".format(
                    step, total, head, state, extra, time.time() - began), flush=True)
            if args.save_every and step % args.save_every == 0:
                save_checkpoint(out, model, opt, step, config, struct_weight, pos_weight, state_weight)
                if args.snapshot_every and step % args.snapshot_every == 0:
                    save_checkpoint(snapshot_path(out, step), model, opt, step, config,
                                    struct_weight, pos_weight, state_weight)
            if args.val_every and step % args.val_every == 0:
                value = mean_loss(
                    model, validation, band=args.band, enc_band=args.enc_band, device=args.device
                )
                print("  step {:6d}  val loss {:.4f}".format(step, value), flush=True)

        struct_weight, pos_weight, state_weight = compute_class_weights(model, train_examples, args)
        sample_weights = None
        if args.difficulty_reweight_rate > 0.0 and train_examples:
            sample_weights = difficulty_sample_weights(
                train_examples, args.difficulty_reweight_rate, args.difficulty_reweight_knee
            )
            print("difficulty reweight rate {} knee {}  weight range {:.4f}..{:.4f}".format(
                args.difficulty_reweight_rate, args.difficulty_reweight_knee,
                float(sample_weights.min()), float(sample_weights.max())), flush=True)
        before = mean_loss(
            model, validation, band=args.band, enc_band=args.enc_band, device=args.device
        )
        history = train_steps(
            model, train_examples, steps=args.steps, lr=args.lr,
            band=args.band, enc_band=args.enc_band, seed=args.seed, device=args.device,
            optimizer=optimizer, start_step=start_step, on_step=on_step,
            accum=args.accum, amp=args.amp,
            struct_weight=struct_weight, pos_weight=pos_weight,
            state_weight=state_weight,
            aux_weight=args.aux_weight, difficulty_dropout=args.difficulty_dropout,
            align_weight=args.align_weight, align_sigma=args.align_sigma,
            align_summary_mass=args.align_summary_mass,
            onset_weight=args.onset_weight, chord_weight=args.chord_weight,
            jack_weight=args.jack_weight, tail_weight=args.tail_weight,
            plan_weight=args.plan_weight, plan_teacher_steps=args.plan_teacher_steps,
            plan_dropout=args.plan_dropout, match_weight=args.plan_match_weight,
            plan_level_weight=args.plan_level_weight,
            plan_cells_weight=args.plan_cells_weight,
            sample_weights=sample_weights,
        )
        after = mean_loss(
            model, validation, band=args.band, enc_band=args.enc_band, device=args.device
        )
        print("train loss first {:.4f} last {:.4f} | val loss {:.4f} -> {:.4f}".format(
            history[0], history[-1], before, after))
        if torch.cuda.is_available():
            print("peak cuda memory {:.1f} GiB".format(
                torch.cuda.max_memory_allocated() / 2**30), flush=True)
        save_checkpoint(out, model, optimizer, args.steps, config, struct_weight, pos_weight, state_weight)
        if args.snapshot_every:
            save_checkpoint(snapshot_path(out, args.steps), model, optimizer, args.steps, config,
                            struct_weight, pos_weight, state_weight)
        print("saved", out)

    if val_examples:
        evaluate_examples(model, val_examples, args, count=args.eval_examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

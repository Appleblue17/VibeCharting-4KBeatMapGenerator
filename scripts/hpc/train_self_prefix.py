#!/usr/bin/env python3
"""Self-prefix (DAgger) fine-tune with optional realised-density matching.

Each self-prefix example cuts the model's own generated chart at a bar boundary, feeds that
prefix to the decoder, and trains cross-entropy on the human continuation from that bar.  Cuts are
a mix of random positions and positions inside detected repeated row patterns, so DAgger sees the
states (including loops) it actually visits.  Half the micro-batches stay teacher-forced so the
clean distribution is not forgotten.

`--repeat-weight` adds a contrastive loss between the human continuation and the model's generated
(loop) continuation at a loop cut.  It is off by default; the data and metric are in
`src/vc4k/repetition.py`.

Nothing is frozen by default: the v4a.4 head was calibrated on frozen v3 features, but the debug
run showed its residual event error is now part of the level problem, so the decoder and plan head
train together. The head's window Huber/chart-level losses stay active in the teacher-forced half
so it cannot drift to a target the decoder finds easy. --freeze-encoder / --freeze-plan-head are
kept only to reproduce the earlier isolation protocol.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import numpy as np
import torch

from vc4k.dataset import whole_song_example
from vc4k.model import load_state
from vc4k.osu import load
from vc4k.samples import find_charts, parse_stem_strides, read_difficulty, set_key
from vc4k.repetition import loop_cut_rows, token_row_tokens
from vc4k.selfprefix import (
    contrastive_repetition_loss,
    row_records,
    self_pair_row,
    self_prefix_loss,
)
from vc4k.timing import TimingSchedule
from vc4k.train import batch_loss, build_model, resolve_device


def build(ckpt_path: str, device: str, msd_dim: int = 0):
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    config = checkpoint.get("config", {})
    state = checkpoint["state_dict"]
    model = build_model(
        d_model=config.get("d_model", 64), nhead=4,
        enc_layers=config.get("layers", 2), dec_layers=config.get("layers", 2),
        conv_stride=config.get("conv_stride", 4),
        stem_strides=parse_stem_strides(config.get("stem_strides")),
        dropout=config.get("dropout", 0.1),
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
        msd_dim=msd_dim,
    )
    load_state(model, state, allow_plan_migration=True)
    model.to(device)
    return model, config


EXCLUDE_SETS = ("1072867,1128596,1307846,1347618,1359424,1386965,1429714,1557840,1602476,"
                "1638216,1677199,1736080,1921040,1925249,1961221,1984411,2019520,2021201,"
                "2163301,2170099,2347454,272785,415886,424743,434405,587439,598277,642016,"
                "829383,928232")


def load_teacher_examples(model, data_root, cache_dir, exclude_sets, limit, seed,
                          msd_targets=None):
    """Whole-song teacher examples from the full corpus (held-out sets excluded)."""
    excluded = {s.strip() for s in str(exclude_sets or "").split(",") if s.strip()}
    charts = [c for c in find_charts(Path(data_root), require_audio=False)
              if set_key(c[0]) not in excluded]
    random.Random(seed).shuffle(charts)
    if limit:
        charts = charts[:limit]
    examples = []
    skipped = 0
    for folder, osu_path, _audio in charts:
        cached = Path(cache_dir) / (folder.name + ".npy")
        if not cached.exists():
            skipped += 1
            continue
        try:
            beatmap = load(osu_path)
            schedule = TimingSchedule.from_beatmap(beatmap)
            mel = np.load(cached)
            example = whole_song_example(
                beatmap, schedule, mel, difficulty=read_difficulty(folder), window="audio",
                plan_window_bars=model.plan_window_bars)
            if len(example.mel) // model.conv_stride > model.max_audio_tokens:
                skipped += 1
                continue
            if len(example.head_ids) - 1 > model.max_tokens:
                skipped += 1
                continue
            if msd_targets is not None:
                target = msd_targets.get(folder.name)
                if target is None:
                    skipped += 1
                    continue
                example.msd = target
            examples.append(example)
        except Exception as error:
            skipped += 1
            if skipped <= 5:
                print("  teacher skip", folder.name, str(error)[:100], flush=True)
    print("teacher examples {} ({} skipped, {} charts)".format(
        len(examples), skipped, len(charts)), flush=True)
    return examples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--prefix-dir", required=True)
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--teacher-data", default=None,
                        help="full teacher corpus; defaults to the prefix songs")
    parser.add_argument("--teacher-cache", default=None,
                        help="mel cache for the teacher corpus; defaults to --cache")
    parser.add_argument("--teacher-limit", type=int, default=0,
                        help="0 = all teacher charts; otherwise a deterministic subset")
    parser.add_argument("--exclude-sets", default=EXCLUDE_SETS,
                        help="comma-separated held-out beatmapsets")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--slow-lr", type=float, default=1e-5,
                        help="lr for encoder-side tensors and the plan head; the decoder keeps --lr")
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--self-prob", type=float, default=0.75)
    parser.add_argument("--match-weight", type=float, default=0.0,
                        help="weight of the realised rows/events moment matching term")
    parser.add_argument("--plan-gain", type=float, default=1.0,
                        help="scale the plan fed to the decoder and its matching target; 1.0 is "
                             "the trained signal, >1 is the authority probe")
    parser.add_argument("--plan-channel-gain", default=None, metavar="ROWS,CELLS,HOLD",
                        help="per-channel plan multipliers applied before plan_proj, e.g. "
                             "2,1,1 to amplify rows without raising the cells target")
    parser.add_argument("--plan-level-weight", type=float, default=1.0,
                        help="chart-level plan-head loss in the teacher-forced half; keeps an "
                             "unfrozen head from drifting its absolute level")
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="reproduce the old protocol: keep stem/encoder fixed")
    parser.add_argument("--freeze-plan-head", action="store_true",
                        help="reproduce the old protocol: keep plan_out fixed")
    parser.add_argument("--plan-free", action="store_true",
                        help="zero the plan contribution, disable plan losses, and freeze the "
                             "plan head; the plan weights stay in the checkpoint for fallback")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--self-cuts", type=int, default=6,
                        help="random BAR cuts per self-prefix song; loop cuts are added")
    parser.add_argument("--save-every", type=int, default=0,
                        help="also save a checkpoint every N steps (0 = final only)")
    parser.add_argument("--repeat-weight", type=float, default=0.0,
                        help="weight of the human-vs-generated contrastive repetition loss")
    parser.add_argument("--repeat-max-period", type=int, default=32,
                        help="largest tandem period scanned for a loop cut")
    parser.add_argument("--repeat-min-span", type=int, default=16,
                        help="minimum rows covered by a tandem loop")
    parser.add_argument("--repeat-min-repeats", type=float, default=3.0,
                        help="minimum periods before the tiered loop rule applies")
    parser.add_argument("--repeat-min-identical", type=int, default=8,
                        help="minimum consecutive identical chords treated as a stutter")
    parser.add_argument("--repeat-song-prob", type=float, default=0.75,
                        help="fraction of self examples drawn from songs with a loop negative; "
                             "the 1k prefix pool has only ~1.6%% severe loops, so a formal run "
                             "needs oversampling to make the contrast term effective")
    parser.add_argument("--repeat-loop-prob", type=float, default=0.9,
                        help="probability that a self example from a repeat song uses a loop "
                             "cut instead of a random cut")
    parser.add_argument("--repeat-margin", type=float, default=1.0,
                        help="NLL margin between human and loop continuations")
    parser.add_argument("--msd-targets", default=None,
                        help="npz with songs[N] and msd[N,8] targets for the Etterna auxiliary head")
    parser.add_argument("--msd-weight", type=float, default=0.0,
                        help="weight of the MSD Huber loss; 0 disables the auxiliary head")
    parser.add_argument("--msd-dim", type=int, default=8,
                        help="width of the MSD head (8 for Etterna MSD)")
    parser.add_argument("--dry-run", action="store_true",
                        help="build examples and cut pools, print counts, then exit")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not 0.0 <= args.self_prob <= 1.0:
        parser.error("--self-prob must be in [0, 1]")
    if args.match_weight < 0.0:
        parser.error("--match-weight must be >= 0")
    if args.plan_gain < 0.0:
        parser.error("--plan-gain must be >= 0")
    if args.plan_free:
        args.plan_gain = 0.0
        args.match_weight = 0.0
        args.plan_level_weight = 0.0
        args.freeze_plan_head = True
    plan_channel_gain = None
    if args.plan_channel_gain is not None:
        try:
            plan_channel_gain = [float(v) for v in args.plan_channel_gain.split(",")]
        except ValueError:
            parser.error("--plan-channel-gain must be three comma-separated numbers")
        if len(plan_channel_gain) != 3:
            parser.error("--plan-channel-gain must be three comma-separated numbers")
    if args.self_cuts < 1:
        parser.error("--self-cuts must be >= 1")
    if args.repeat_weight < 0.0:
        parser.error("--repeat-weight must be >= 0")
    if not 0.0 <= args.repeat_song_prob <= 1.0:
        parser.error("--repeat-song-prob must be in [0, 1]")
    if not 0.0 <= args.repeat_loop_prob <= 1.0:
        parser.error("--repeat-loop-prob must be in [0, 1]")
    if args.repeat_max_period < 1:
        parser.error("--repeat-max-period must be >= 1")
    if args.repeat_min_span < 2:
        parser.error("--repeat-min-span must be >= 2")
    if args.repeat_min_repeats < 1.0:
        parser.error("--repeat-min-repeats must be >= 1")
    if args.repeat_min_identical < 2:
        parser.error("--repeat-min-identical must be >= 2")
    if args.repeat_margin < 0.0:
        parser.error("--repeat-margin must be >= 0")
    if args.msd_weight < 0.0:
        parser.error("--msd-weight must be >= 0")
    if args.msd_weight > 0.0 and not args.msd_targets:
        parser.error("--msd-targets is required when --msd-weight > 0")
    if args.msd_targets and args.msd_dim < 1:
        parser.error("--msd-dim must be >= 1 when MSD targets are supplied")

    device = resolve_device(args.device)
    msd_dim = args.msd_dim if args.msd_targets else 0
    model, config = build(args.ckpt, device, msd_dim=msd_dim)
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)
    prefix_dir = Path(args.prefix_dir)
    songs = sorted(path.stem for path in prefix_dir.glob("*.npz"))
    if not songs:
        raise SystemExit("no generated prefixes in " + str(prefix_dir))
    msd_targets = None
    if args.msd_targets:
        msd_data = np.load(args.msd_targets)
        target_songs = [str(song) for song in msd_data["songs"]]
        target_values = np.asarray(msd_data["msd"], dtype=np.float32)
        if target_values.ndim != 2 or target_values.shape[1] != model.msd_dim:
            raise SystemExit(
                "MSD target shape {} does not match head width {}".format(
                    target_values.shape, model.msd_dim))
        msd_targets = {song: target_values[index].tolist()
                       for index, song in enumerate(target_songs)}
        print("MSD targets {} songs, dim {}".format(len(msd_targets), model.msd_dim),
              flush=True)
    self_examples = {}
    for song in songs:
        folder = Path(args.data_root) / song
        osu_path = sorted(folder.glob("*.osu"))[0]
        beatmap = load(osu_path)
        schedule = TimingSchedule.from_beatmap(beatmap)
        mel = np.load(Path(args.cache) / (song + ".npy"))
        example = whole_song_example(
            beatmap, schedule, mel, difficulty=read_difficulty(folder), window="audio",
            plan_window_bars=model.plan_window_bars)
        if msd_targets is not None:
            example.msd = msd_targets.get(song)
        self_examples[song] = example
    songs = [song for song in songs if self_examples[song].n_bars >= 2]
    print("self-prefix songs", len(songs), flush=True)

    # DAgger coverage: each song gets several random cuts plus cuts whose human continuation
    # starts inside a detected repeated row pattern. The latter is what the old 50%/75% schedule
    # missed: a loop before the cut was entirely inside the frozen prefix.
    cut_pools: dict[str, list[int]] = {}
    repeat_cut_pools: dict[str, list[int]] = {}
    entry_pools: dict[str, list[int]] = {}
    inside_pools: dict[str, list[int]] = {}
    before_pools: dict[str, list[int]] = {}
    after_pools: dict[str, list[int]] = {}
    cut_rng = random.Random(args.seed + 1)
    for song in songs:
        example = self_examples[song]
        generated = np.load(prefix_dir / (song + ".npz"))
        heads = generated["heads"]
        states = generated["states"]
        n_bars = int(generated["bars"])
        rows, _ = token_row_tokens(
            heads, states, bar_slots=example.bar_slots, meter=example.meter)
        records = row_records(heads, states, example.bar_slots, example.meter)
        if len(rows) != len(records):
            raise SystemExit("row/token mismatch for " + song)
        # The human break decides where an inside cut is a real correction, not a forced break
        # on a music-aligned repeat.
        human_records = row_records(
            example.head_ids, example.state_ids, example.bar_slots, example.meter)
        token_of_row = [record.token_index for record in records]
        row_cuts = loop_cut_rows(
            rows,
            min_identical=args.repeat_min_identical,
            max_period=args.repeat_max_period,
            min_span=args.repeat_min_span,
            min_repeats=args.repeat_min_repeats,
            row_slots=[record.slot for record in records],
            human_rows=[(record.slot, record.columns) for record in human_records],
        )
        before_cuts = [token_of_row[index] for index in row_cuts["before"]
                       if 0 <= index < len(token_of_row)]
        entry_cuts = [token_of_row[index] for index in row_cuts["entry"]
                      if 0 <= index < len(token_of_row)]
        inside_cuts = [token_of_row[index] for index in row_cuts["inside"]
                       if 0 <= index < len(token_of_row)]
        after_cuts = [token_of_row[index] for index in row_cuts["after"]
                      if 0 <= index < len(token_of_row)]
        random_pool = [record.token_index for record in records]
        if len(random_pool) > args.self_cuts:
            base_cuts = sorted(cut_rng.sample(random_pool, args.self_cuts))
        else:
            base_cuts = list(random_pool)
        loop_cuts_all = sorted(set(before_cuts + entry_cuts + inside_cuts + after_cuts))
        # Contrast is only before/entry/inside: after is recovery and random cuts are not wrong
        # cases.  Inside and entry are sampled uniformly with before, not by category weight.
        neg_cuts = (sorted(set(before_cuts + entry_cuts + inside_cuts))
                    if args.repeat_weight > 0.0 else [])
        cuts = sorted(set(base_cuts + loop_cuts_all))
        cut_pools[song] = cuts
        repeat_cut_pools[song] = neg_cuts
        entry_pools[song] = entry_cuts
        inside_pools[song] = inside_cuts
        before_pools[song] = before_cuts
        after_pools[song] = after_cuts
    repeat_songs = [song for song in songs if repeat_cut_pools.get(song)]
    loop_songs = len(repeat_songs)
    if args.repeat_weight > 0.0:
        print("repetition negatives: {} songs with a tiered loop cut".format(
            loop_songs), flush=True)
        print("repeat-song oversampling probability {:.2f}".format(
            args.repeat_song_prob), flush=True)
    print("self-prefix cuts: {} songs, {} total candidate cuts".format(
        len(cut_pools), sum(len(pool) for pool in cut_pools.values())), flush=True)
    if args.repeat_weight > 0.0:
        print("loop cut pool: before {} entry {} inside {} after {} unique negatives {}".format(
            sum(len(pool) for pool in before_pools.values()),
            sum(len(pool) for pool in entry_pools.values()),
            sum(len(pool) for pool in inside_pools.values()),
            sum(len(pool) for pool in after_pools.values()),
            sum(len(pool) for pool in repeat_cut_pools.values())), flush=True)
    if args.dry_run:
        print("dry run: stopping before teacher load and optimizer", flush=True)
        return 0

    if args.teacher_data:
        teacher_examples = load_teacher_examples(
            model, args.teacher_data, args.teacher_cache or args.cache,
            args.exclude_sets, args.teacher_limit, args.seed, msd_targets=msd_targets)
        if not teacher_examples:
            raise SystemExit("no teacher examples loaded")
    else:
        teacher_examples = list(self_examples.values())
        print("teacher songs", len(teacher_examples), "(prefix set)", flush=True)

    if args.msd_weight > 0.0:
        missing = [index for index, example in enumerate(teacher_examples)
                   if example.msd is None]
        if missing:
            raise SystemExit(
                "{} teacher examples have no MSD target".format(len(missing)))

    frozen_prefixes = ()
    if args.freeze_encoder:
        # Freeze every encoder-side tensor that changes the memory: enc/stem alone left diff.*
        # and bar_pos.* trainable, and the frozen-head probe still drifted 12-24% on rows/bar.
        frozen_prefixes += ("enc.", "stem.", "diff.", "bar_pos.")
    if args.freeze_plan_head:
        frozen_prefixes += ("plan_out.", "plan_proj.")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith(frozen_prefixes))
    trainable = [p for p in model.parameters() if p.requires_grad]
    slow_prefixes = ("enc.", "stem.", "diff.", "bar_pos.", "plan_out.")
    slow = [p for name, p in model.named_parameters()
            if p.requires_grad and name.startswith(slow_prefixes)]
    fast = [p for name, p in model.named_parameters()
            if p.requires_grad and not name.startswith(slow_prefixes)]
    print("trainable {} tensors / {} parameters  frozen {}".format(
        len(trainable), sum(p.numel() for p in trainable),
        list(frozen_prefixes)), flush=True)
    print("lr groups: fast {} tensors @ {:.2g}, slow {} tensors @ {:.2g}".format(
        len(fast), args.lr, len(slow), args.slow_lr), flush=True)
    groups = []
    if fast:
        groups.append({"params": fast, "lr": args.lr})
    if slow:
        groups.append({"params": slow, "lr": args.slow_lr})
    optimizer = torch.optim.Adam(groups)
    model.train()
    rng = random.Random(0)
    # batch_loss draws the teacher-forcing/dropout probabilities with torch.rand on CPU, so this
    # generator must be a CPU generator even when the model is on CUDA. A CUDA generator raises
    # "Expected a 'cpu' device type for generator".
    generator = torch.Generator().manual_seed(0)
    # The teacher-forced half must see the same conditioning as generation: the predicted plan,
    # not the gold profile and not no plan at all. Without this the decoder learned two different
    # input distributions in the two halves. The match target is now the conditioning plan in both
    # halves, not gold in one and predicted in the other.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(path: Path) -> None:
        checkpoint = torch.load(args.ckpt, map_location="cpu")
        checkpoint["state_dict"] = model.state_dict()
        checkpoint["config"] = {**checkpoint.get("config", {}),
                                "self_prefix_steps": args.steps,
                                "self_prefix_lr": args.lr,
                                "self_prefix_slow_lr": args.slow_lr,
                                "self_prefix_match_weight": args.match_weight,
                                "self_prefix_plan_gain": args.plan_gain,
                                "self_prefix_plan_free": args.plan_free,
                                "self_prefix_plan_channel_gain": plan_channel_gain,
                                "self_prefix_plan_level_weight": args.plan_level_weight,
                                "self_prefix_cuts": args.self_cuts,
                                "self_prefix_repeat_weight": args.repeat_weight,
                                "self_prefix_repeat_max_period": args.repeat_max_period,
                                "self_prefix_repeat_min_span": args.repeat_min_span,
                                "self_prefix_repeat_min_repeats": args.repeat_min_repeats,
                                "self_prefix_repeat_min_identical": args.repeat_min_identical,
                                "self_prefix_repeat_margin": args.repeat_margin,
                                "self_prefix_repeat_song_prob": args.repeat_song_prob,
                                "self_prefix_repeat_loop_prob": args.repeat_loop_prob,
                                "msd_dim": model.msd_dim,
                                "msd_weight": args.msd_weight,
                                "msd_targets": Path(args.msd_targets).name if args.msd_targets else None}
        torch.save(checkpoint, path)
        print("saved", path, flush=True)

    if args.plan_free:
        # batch_loss with no plan losses passes plan=None, so the model predicts the plan
        # internally; plan_gain=0 then removes its contribution from the decoder.
        plan_kwargs = {"plan_gain": 0.0}
    elif model.plan_window_bars > 0:
        plan_kwargs = {"plan_weight": 1.0, "plan_teacher_prob": 0.0, "generator": generator,
                       "match_weight": args.match_weight, "plan_gain": args.plan_gain,
                       "plan_channel_gain": plan_channel_gain,
                       "plan_level_weight": args.plan_level_weight}
    else:
        plan_kwargs = {}
    for step in range(args.steps):
        optimizer.zero_grad()
        total = 0.0
        used = 0
        repeat_total = 0.0
        repeat_used = 0
        for _ in range(args.accum):
            if rng.random() < args.self_prob:
                if (args.repeat_weight > 0.0 and repeat_songs
                        and rng.random() < args.repeat_song_prob):
                    song = rng.choice(repeat_songs)
                else:
                    song = rng.choice(songs)
                example = self_examples[song]
                generated = np.load(prefix_dir / (song + ".npz"))
                pool = cut_pools[song]
                if not pool:
                    continue
                neg_cuts = repeat_cut_pools.get(song, [])
                if args.repeat_weight > 0.0 and neg_cuts and rng.random() < args.repeat_loop_prob:
                    # Uniform over the combined before/entry/inside pool.  No category weights:
                    # inside naturally dominates because a loop yields many more inside cuts.
                    cut = rng.choice(neg_cuts)
                else:
                    cut = rng.choice(pool)
                pair = self_pair_row(example, generated, cut, continuation="human")
                if pair is None:
                    continue
                loss, positive_nll = self_prefix_loss(
                    model, example, *pair, device, band, enc_band,
                    match_weight=args.match_weight, return_nll=True,
                    plan_gain=args.plan_gain, plan_channel_gain=plan_channel_gain)
                if args.repeat_weight > 0.0 and cut in neg_cuts:
                    negative = self_pair_row(
                        example, generated, cut, continuation="generated")
                    if negative is not None:
                        _, negative_nll = self_prefix_loss(
                            model, example, *negative, device, band, enc_band,
                            match_weight=0.0, return_nll=True,
                            plan_gain=args.plan_gain,
                            plan_channel_gain=plan_channel_gain)
                        repetition = contrastive_repetition_loss(
                            positive_nll, negative_nll, margin=args.repeat_margin)
                        loss = loss + args.repeat_weight * repetition
                        repeat_total += float(repetition.detach())
                        repeat_used += 1
            else:
                example = rng.choice(teacher_examples)
                loss, _, _ = batch_loss(
                    model, example, device, band=band, enc_band=enc_band,
                    msd_weight=args.msd_weight, msd_target=example.msd, **plan_kwargs)
            (loss / args.accum).backward()
            total += float(loss.detach()) / args.accum
            used += 1
        if used == 0:
            continue
        proj_grad = torch.zeros(())
        if model.plan_window_bars > 0 and model.plan_proj.weight.grad is not None:
            proj_grad = model.plan_proj.weight.grad.abs().mean()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 10 == 0:
            extra = ""
            if model.plan_window_bars > 0:
                extra = "  plan_proj |g| {:.3g}".format(float(proj_grad))
            if args.repeat_weight > 0.0:
                mean_repeat = repeat_total / repeat_used if repeat_used else 0.0
                extra += "  repeat {:.3f} ({} this step)".format(mean_repeat, repeat_used)
            print("  step {:4d}  loss {:.4f}  self {:.0f}%{}".format(
                step + 1, total, 100.0 * args.self_prob, extra), flush=True)
        if args.save_every and (step + 1) % args.save_every == 0:
            save_checkpoint(out.with_name(
                "{}_step{}{}".format(out.stem, step + 1, out.suffix)))

    save_checkpoint(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

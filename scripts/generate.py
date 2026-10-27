#!/usr/bin/env python3
"""Generate a 4K chart for one song with a trained checkpoint.

The default is one whole-song pass: the mel is fed through the encoder once and the decoder runs
the incremental KV cache to the end of the chart, so decoding is linear in rows. --crop falls back
to consecutive fixed-bar windows (each decoded independently), which is faster to smoke-test but
throws away cross-window context.

Decoding samples by default (--temperature): the chart target is multimodal, so greedy argmax
follows the marginal and collapses onto a coarse-grid template regardless of the audio.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/generate.py --osu SONG.osu --out out.osu
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from vc4k.audio import log_mel_for_song
from vc4k.dataset import bar_slot_spans, crop_mel, tokens_by_bar, window_profile
from vc4k.osu import load, set_format_version
from vc4k.osu_writer import notes_to_hitobject_lines, replace_hitobjects, strip_online_ids
from vc4k.osz import package_osz
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import (
    R,
    decode_notes,
    encode_tokens,
    first_audible_bar,
    first_bar_of,
    from_ids,
)
from vc4k.samples import find_audio, parse_stem_strides, read_difficulty
from vc4k.model import load_state
from vc4k.train import build_model, resolve_device


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osu", required=True, help="source chart (timing is taken from it)")
    parser.add_argument("--out", required=True, help="rendered .osu to write")
    parser.add_argument("--version", default=None,
                        help="override the chart's Version: line (difficulty name), e.g. to tag the run")
    parser.add_argument("--ckpt", default="data/vc4k/out/stage1_real.pt")
    parser.add_argument("--n-bars", type=int, default=2,
                        help="window size in bars when --crop is used")
    parser.add_argument("--difficulty", type=float, default=None,
                        help="override the difficulty conditioning value")
    parser.add_argument("--format-version", type=int, default=None,
                        help="force 14 (stable) or 128 (lazer)")
    parser.add_argument("--crop", action="store_true",
                        help="decode non-overlapping --n-bars windows (default: one whole-song pass)")
    parser.add_argument("--max-windows", type=int, default=None,
                        help="stop after N windows (only with --crop; smoke test)")
    parser.add_argument("--no-cache", action="store_true",
                        help="disable the incremental KV cache and recompute the full prefix each "
                             "step (slow; diagnostic for cache-dependent repetition)")
    parser.add_argument("--osz-dir", default=None, help="also package an importable .osz here")
    parser.add_argument("--attention", default=None, choices=("banded", "dense"),
                        help="override the checkpoint's attention mode")
    parser.add_argument("--plan-mode", default="predicted",
                        choices=("predicted", "zero", "mean", "rolled", "oracle"),
                        help="diagnostic intervention on the plan vector: predicted (default), "
                             "zero, the window mean, windows rolled by one, or the human profile")
    parser.add_argument("--plan-gain", type=float, default=1.0,
                        help="scale the projected plan without changing the checkpoint; 1.0 is "
                             "the trained signal, >1 tests whether the decoder under-weights it")
    parser.add_argument("--plan-channel-gain", default=None, metavar="ROWS,CELLS,HOLD",
                        help="per-channel plan multipliers applied before plan_proj, e.g. "
                             "2,1,1 to amplify rows without raising the cells target")


    parser.add_argument("--temperature", type=float, default=1.0,
                        help="sampling temperature (0 = greedy argmax). Greedy collapses to a "
                             "coarse-grid template, so sampling is the default for inference")
    parser.add_argument("--top-k", type=int, default=0,
                        help="restrict sampling to the top-k logits per step (0 = all)")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for sampled decoding, for reproducible output")
    parser.add_argument("--struct-bias", type=float, default=0.0,
                        help="diagnostic: constant added to the POS logit during decoding. Positive "
                             "emits more rows/notes, negative fewer; used by the count-control probe")
    parser.add_argument("--role-decode", default="marginal", choices=("marginal", "joint"),
                        help="how the factored head picks BAR vs POS: marginal (decide the role from "
                             "p(s), then the position) or joint (argmax the joint token distribution)")
    parser.add_argument("--logit-adjust", action=argparse.BooleanOptionalAction, default=None,
                        help="sample from softmax(logits - log w) to undo weighted-CE reweighting "
                             "(weights come from the checkpoint; ISSUE-RECORD appendix). Default: on "
                             "whenever the checkpoint stores weights, off otherwise; --no-logit-adjust "
                             "forces raw logits")
    parser.add_argument("--max-hold-beats", type=float, default=32.0,
                        help="decode-time hold guard: force-close a hold still open after this many "
                             "beats (a warning is logged for each correction). 0 disables it. The "
                             "human p99.99 hold is ~40 beats; 32 catches the abandoned-hold bug "
                             "while touching <0.02%% of real holds")
    parser.add_argument("--device", default="auto",
                        help="'auto' (cuda when available), 'cuda', 'cuda:1', 'cpu', ...")
    args = parser.parse_args()
    channel_gain = None
    if args.plan_channel_gain is not None:
        try:
            channel_gain = [float(v) for v in args.plan_channel_gain.split(",")]
        except ValueError:
            parser.error("--plan-channel-gain must be three comma-separated numbers")
        if len(channel_gain) != 3:
            parser.error("--plan-channel-gain must be three comma-separated numbers")
    args.device = resolve_device(args.device)

    import logging

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    max_hold_beats = args.max_hold_beats if args.max_hold_beats and args.max_hold_beats > 0 else None
    guard_report: list = []

    checkpoint = torch.load(args.ckpt, map_location="cpu")
    config = checkpoint.get("config", {})
    state = checkpoint["state_dict"]
    model = build_model(
        d_model=config.get("d_model", 64),
        nhead=4,
        enc_layers=config.get("layers", 2),
        dec_layers=config.get("layers", 2),
        conv_stride=config.get("conv_stride", 4),
        stem_strides=parse_stem_strides(config.get("stem_strides")),
        dropout=0.0,
        attention=args.attention or config.get("attention", "banded"),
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
    model.to(args.device)
    model.eval()
    # Class weights live in the checkpoint so --logit-adjust can undo the weighted-CE reweighting
    # factor by factor (structural / position / key state).
    struct_weight = checkpoint.get("struct_weight")
    pos_weight = checkpoint.get("pos_weight")
    state_weight = checkpoint.get("state_weight")
    if struct_weight is not None:
        struct_weight = struct_weight.to(args.device)
    if pos_weight is not None:
        pos_weight = pos_weight.to(args.device)
    if state_weight is not None:
        state_weight = state_weight.to(args.device)
    # Auto-enable the correction for a weighted-trained checkpoint (ISSUE-RECORD appendix): raw
    # weighted logits over-draw rare subdivisions at sampling time, which cost ~0.12-0.19 onset-F1
    # in the ISS-22 ablation. Unweighted checkpoints are unaffected and need no flag.
    has_weights = any(w is not None for w in (struct_weight, pos_weight, state_weight))
    logit_adjust = has_weights if args.logit_adjust is None else args.logit_adjust
    if logit_adjust and not has_weights:
        print("note: --logit-adjust set but the checkpoint stores no weights; using raw logits")
        logit_adjust = False
    print("loaded", args.ckpt, "({} params, device {})".format(
        sum(p.numel() for p in model.parameters()), args.device))

    osu_path = Path(args.osu)
    beatmap = load(osu_path)
    if not beatmap.is_mania or beatmap.keycount != 4:
        raise SystemExit("only osu!mania 4K charts are supported")
    schedule = TimingSchedule.from_beatmap(beatmap)
    audio = find_audio(osu_path.parent)
    mel, _ = log_mel_for_song(audio, schedule)

    difficulty = args.difficulty
    if difficulty is None:
        difficulty = read_difficulty(osu_path.parent)
    difficulty_tensor = torch.tensor([[float(difficulty)]], device=args.device)
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)

    first = first_audible_bar(schedule, first_bar_of(beatmap, schedule))
    last_bar = max(first, schedule.bar_and_beat((len(mel) - 1) / R)[0])
    notes = []
    seen = set()

    def plan_for(crop, bar_slots, start, meter):
        """Plan vector for one decode, possibly intervened on (diagnostic only)."""
        if getattr(model, "plan_window_bars", 0) <= 0:
            return None
        width = model.plan_window_bars
        if args.plan_mode == "oracle":
            by_bar = tokens_by_bar(encode_tokens(beatmap, schedule), first)
            profile = window_profile(by_bar, start, len(bar_slots), width)
            return torch.tensor(profile, dtype=torch.float32, device=args.device)[None]
        crop_tensor = torch.tensor(crop[None], dtype=torch.float32, device=args.device)
        with torch.no_grad():
            memory = model.encode(crop_tensor, difficulty_tensor, enc_band=enc_band,
                                  meter=meter, bar_slots=bar_slots)
            plan = model.predict_plan(memory, bar_slots)
        if plan is None:
            return None
        if args.plan_mode == "zero":
            return torch.zeros_like(plan)
        if args.plan_mode == "mean":
            return plan.mean(dim=1, keepdim=True).expand_as(plan).contiguous()
        if args.plan_mode == "rolled":
            return torch.roll(plan, shifts=1, dims=1)
        return plan

    def collect(tokens, start):
        for note in decode_notes(tokens, schedule, first_bar=start):
            key = (round(note.beat, 6), note.column)
            if key not in seen:
                seen.add(key)
                notes.append(note)

    if not args.crop:
        bar_slots = bar_slot_spans(schedule, first, last_bar)
        crop = crop_mel(mel, schedule, first, last_bar - first + 1)
        heads, states = model.generate(
            torch.tensor(crop[None], dtype=torch.float32, device=args.device),
            difficulty_tensor,
            bars=len(bar_slots),
            meter=schedule.meter_of_bar(first),
            band=band,
            enc_band=enc_band,
            bar_slots=bar_slots,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
            use_cache=not args.no_cache,
            struct_weight=struct_weight,
            pos_weight=pos_weight,
            state_weight=state_weight,
            logit_adjust=logit_adjust,
            role_decode=args.role_decode,
            max_hold_beats=max_hold_beats,
            guard_report=guard_report,
            plan=plan_for(crop, bar_slots, first, schedule.meter_of_bar(first)),
            plan_gain=args.plan_gain,
            plan_channel_gain=channel_gain,
            struct_bias=args.struct_bias,
        )
        collect(from_ids(heads, states), first)
        print("  whole song  bars {:d}  notes {}".format(len(bar_slots), len(notes)))
    else:
        for window_index, start in enumerate(range(first, last_bar + 1, args.n_bars)):
            if args.max_windows is not None and window_index >= args.max_windows:
                break
            meter = schedule.meter_of_bar(start)
            bar_slots = bar_slot_spans(schedule, start, start + args.n_bars - 1)
            crop = crop_mel(mel, schedule, start, args.n_bars)
            heads, states = model.generate(
                torch.tensor(crop[None], dtype=torch.float32, device=args.device),
                difficulty_tensor,
                bars=len(bar_slots),
                meter=meter,
                band=band,
                enc_band=enc_band,
                bar_slots=bar_slots,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=args.seed,
                use_cache=not args.no_cache,
                struct_weight=struct_weight,
                pos_weight=pos_weight,
                state_weight=state_weight,
                logit_adjust=logit_adjust,
                max_hold_beats=max_hold_beats,
                guard_report=guard_report,
                plan=plan_for(crop, bar_slots, start, meter),
                plan_gain=args.plan_gain,
                plan_channel_gain=channel_gain,
                struct_bias=args.struct_bias,
            )
            collect(from_ids(heads, states), start)
            print("  bar {:5d}  notes {}".format(start, len(notes)))

    if max_hold_beats is not None:
        print("  hold guard: {}".format(
            "corrected {} hold(s) longer than {:g} beats".format(len(guard_report), max_hold_beats)
            if guard_report else "no corrections (limit {:g} beats)".format(max_hold_beats)
        ))

    text = replace_hitobjects(
        osu_path.read_text(encoding="utf-8-sig"),
        notes_to_hitobject_lines(notes, schedule),
    )
    text = strip_online_ids(text)
    if args.version is not None:
        text = re.sub(r"(?m)^Version:.*$", lambda _: "Version:" + args.version, text)
    if args.format_version is not None:
        text = set_format_version(text, args.format_version)
    Path(args.out).write_text(text, encoding="utf-8")
    print("wrote", args.out, "({} notes)".format(len(notes)))

    if args.osz_dir:
        osz = Path(args.osz_dir) / (osu_path.parent.name + ".osz")
        osz.parent.mkdir(parents=True, exist_ok=True)
        package_osz(args.out, osu_path.parent, osz)
        print("wrote", osz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

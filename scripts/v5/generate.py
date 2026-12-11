#!/usr/bin/env python3
"""Generate one chart with a v5 style-conditioned checkpoint."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch

from vc4k.audio import log_mel_for_song
from vc4k.dataset import bar_slot_spans, crop_mel
from vc4k.model import load_state
from vc4k.osu import load, set_format_version
from vc4k.osu_writer import notes_to_hitobject_lines, replace_hitobjects, strip_online_ids
from vc4k.osz import package_osz
from vc4k.repair import repair_min_gaps
from vc4k.samples import find_audio, parse_stem_strides, read_difficulty
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import R, decode_notes, first_audible_bar, first_bar_of, from_ids
from vc4k.train import resolve_device
from vc4k.v5 import V5Model


def parse_style(value: str | None, n_dims: int = 8):
    if not value:
        return None, None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != n_dims:
        raise SystemExit(
            "--style must have {} comma-separated values; use _ for blank".format(n_dims))
    values, mask = [], []
    for part in parts:
        if part in ("", "_", "?"):
            values.append(0.0)
            mask.append(0.0)
        else:
            values.append(float(part))
            mask.append(1.0)
    return values, mask


def build_model(ckpt: str, device: str):
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    state = checkpoint["state_dict"]
    stem_strides = parse_stem_strides(config.get("stem_strides"))
    # v4/v5 checkpoints written before stem_strides was persisted still carry the four-block
    # (1,2,2,2) ConvNeXt stem; infer it from the state dict so old checkpoints stay loadable.
    if stem_strides is None and "stem.net.3.conv.weight" in state:
        stem_strides = (1, 2, 2, 2)
    # Likewise, pre-fix checkpoints omit rope; no learned position table means RoPE was used.
    rope = config.get("rope")
    if rope is None:
        rope = "enc_pos.weight" not in state
    model = V5Model(
        n_mels=80, d_model=config.get("d_model", 256), nhead=4,
        enc_layers=config.get("layers", 6), dec_layers=config.get("layers", 6),
        conv_stride=config.get("conv_stride", 8),
        stem_strides=stem_strides,
        dropout=0.0, max_bars=state["bar_pos.weight"].shape[0],
        max_audio_tokens=(state["enc_pos.weight"].shape[0] if "enc_pos.weight" in state
                          else config.get("max_audio_tokens", 16384)),
        max_tokens=(state["dec_pos.weight"].shape[0] if "dec_pos.weight" in state
                    else config.get("max_tokens", 16384)),
        cross_band=config.get("cross_band", 128), rope=bool(rope),
        state_head="joint", time_embed=True, plan_window_bars=0,
        window_bars=config.get("window_bars", 8),
        window_channels=config.get("window_channels", 6),
        window_layers=config.get("window_layers", 2),
        max_windows=config.get("max_windows", 256),
        style_dims=config.get("style_dims", 7),
    )
    load_state(model, state)
    model.to(device).eval()
    return model, config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osu", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--style", default=None,
                        help="eight comma-separated style values; _ leaves a dim blank")
    parser.add_argument("--cfg-scale", type=float, default=1.0,
                        help="style classifier-free guidance scale (1 = conditional, 1.5-3 stronger)")
    parser.add_argument("--style-scale", type=float, default=1.0,
                        help="direct multiplier on the style embedding")
    parser.add_argument("--plan-gain", type=float, default=1.0)
    parser.add_argument("--version", default=None)
    parser.add_argument("--difficulty", type=float, default=None)
    parser.add_argument("--format-version", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-hold-beats", type=float, default=32.0)
    parser.add_argument("--repair-min-gap", action=argparse.BooleanOptionalAction, default=True,
                        help="repair same-column minimum gaps; --no-repair-min-gap disables")
    parser.add_argument("--min-gap-ms", type=float, default=None,
                        help="override the star-based same-column gap threshold")
    parser.add_argument("--bar-gate", type=float, default=0.5,
                        help="minimum row position in a non-empty bar before BAR may close it; "
                             "0 disables the early-BAR guard")
    parser.add_argument("--bar-gate-min-rows", type=int, default=1,
                        help="only gate bars that already have at least this many rows")
    parser.add_argument("--role-decode", default="marginal", choices=("marginal", "joint"))
    parser.add_argument("--osz-dir", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    model, config = build_model(args.ckpt, args.device)
    style_values, style_mask = parse_style(args.style, getattr(model, "style_dims", 8))
    style = None if style_values is None else torch.tensor([style_values], device=args.device)
    mask = None if style_mask is None else torch.tensor([style_mask], device=args.device)
    print("loaded", args.ckpt, "({} params, device {})".format(
        sum(p.numel() for p in model.parameters()), args.device))

    osu_path = Path(args.osu)
    beatmap = load(osu_path)
    if not beatmap.is_mania or beatmap.keycount != 4:
        raise SystemExit("only osu!mania 4K charts are supported")
    schedule = TimingSchedule.from_beatmap(beatmap)
    audio = find_audio(osu_path.parent)
    mel, _ = log_mel_for_song(audio, schedule)
    difficulty = args.difficulty if args.difficulty is not None else read_difficulty(osu_path.parent)
    difficulty_tensor = torch.tensor([[float(difficulty)]], device=args.device)
    first = first_audible_bar(schedule, first_bar_of(beatmap, schedule))
    last_bar = max(first, schedule.bar_and_beat((len(mel) - 1) / R)[0])
    bar_slots = bar_slot_spans(schedule, first, last_bar)
    crop = crop_mel(mel, schedule, first, last_bar - first + 1)
    max_hold = args.max_hold_beats if args.max_hold_beats > 0 else None
    heads, states = model.generate(
        torch.tensor(crop[None], dtype=torch.float32, device=args.device),
        difficulty_tensor, bars=len(bar_slots), meter=schedule.meter_of_bar(first),
        band=config.get("band", 16), enc_band=config.get("enc_band", 64),
        bar_slots=bar_slots, temperature=args.temperature, top_k=args.top_k,
        seed=args.seed, max_hold_beats=max_hold, role_decode=args.role_decode,
        style=style, style_mask=mask, cfg_scale=args.cfg_scale, style_scale=args.style_scale,
        plan_gain=args.plan_gain, bar_gate=args.bar_gate,
        bar_gate_min_rows=args.bar_gate_min_rows,
    )
    notes = list(decode_notes(from_ids(heads, states), schedule, first_bar=first))
    gap_report = None
    if args.repair_min_gap:
        notes, gap_report = repair_min_gaps(
            notes, schedule, difficulty, threshold_ms=args.min_gap_ms,
        )
    print("bars", len(bar_slots), "notes", len(notes))
    if gap_report is not None:
        print("gap_repair", gap_report.summary())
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

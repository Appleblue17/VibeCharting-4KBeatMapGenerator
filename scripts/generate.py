#!/usr/bin/env python3
"""Generate a 4K chart for one song with a trained checkpoint.

Whole-song decoding is not implemented yet (generate recomputes the prefix at every step, so a
full-song decode is quadratic), so this runs the model over consecutive fixed-bar windows, decodes
each window with the same banded attention used in training, merges the notes, and writes a
playable .osu (optionally an importable .osz). Replace the windowing with a rolling KV cache once
that lands.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/generate.py --osu SONG.osu --out out.osu
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from vc4k.audio import log_mel_for_song
from vc4k.dataset import crop_mel
from vc4k.osu import load, set_format_version
from vc4k.osu_writer import notes_to_hitobject_lines, replace_hitobjects, strip_online_ids
from vc4k.osz import package_osz
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import R, decode_notes, first_bar_of, from_ids
from vc4k.train import build_model

AUDIO_EXT = (".mp3", ".ogg", ".opus", ".wav", ".flac")


def find_audio(folder: Path) -> Path:
    for candidate in sorted(folder.iterdir()):
        if candidate.suffix.lower() in AUDIO_EXT:
            return candidate
    raise SystemExit("no audio file next to the .osu")


def parse_stem_strides(value):
    """Parse a comma-separated stem-stride string; empty/None means the legacy two-conv stem."""
    if not value:
        return None
    return tuple(int(part) for part in str(value).split(",") if part.strip())


def read_difficulty(folder: Path) -> float:
    meta = folder / "meta.json"
    if meta.exists():
        try:
            return float(json.loads(meta.read_text()).get("difficultyrating") or 0.0)
        except (json.JSONDecodeError, ValueError):
            return 0.0
    return 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osu", required=True, help="source chart (timing is taken from it)")
    parser.add_argument("--out", required=True, help="rendered .osu to write")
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
    parser.add_argument("--osz-dir", default=None, help="also package an importable .osz here")
    parser.add_argument("--attention", default=None, choices=("banded", "dense"),
                        help="override the checkpoint's attention mode")
    args = parser.parse_args()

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
        max_audio_tokens=state["enc_pos.weight"].shape[0],
        max_tokens=state["dec_pos.weight"].shape[0],
    )
    model.load_state_dict(state)
    model.eval()
    print("loaded", args.ckpt, "({} params)".format(sum(p.numel() for p in model.parameters())))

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
    difficulty_tensor = torch.tensor([[float(difficulty)]])
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)

    first = first_bar_of(beatmap, schedule)
    last_bar = max(first, schedule.bar_and_beat((len(mel) - 1) / R)[0])
    notes = []
    seen = set()

    def collect(tokens, start):
        for note in decode_notes(tokens, schedule, first_bar=start):
            key = (round(note.beat, 6), note.column)
            if key not in seen:
                seen.add(key)
                notes.append(note)

    if not args.crop:
        bar_slots = [R * schedule.meter_of_bar(bar) for bar in range(first, last_bar + 1)]
        crop = crop_mel(mel, schedule, first, last_bar - first + 1)
        heads, states = model.generate(
            torch.tensor(crop[None], dtype=torch.float32),
            difficulty_tensor,
            max_steps=len(bar_slots) + sum(bar_slots) + 8,
            meter=schedule.meter_of_bar(first),
            band=band,
            enc_band=enc_band,
            bar_slots=bar_slots,
            max_bars=len(bar_slots),
        )
        collect(from_ids(heads, states), first)
        print("  whole song  bars {:d}  notes {}".format(len(bar_slots), len(notes)))
    else:
        for window_index, start in enumerate(range(first, last_bar + 1, args.n_bars)):
            if args.max_windows is not None and window_index >= args.max_windows:
                break
            meter = schedule.meter_of_bar(start)
            bar_slots = [R * schedule.meter_of_bar(bar) for bar in range(start, start + args.n_bars)]
            crop = crop_mel(mel, schedule, start, args.n_bars)
            heads, states = model.generate(
                torch.tensor(crop[None], dtype=torch.float32),
                difficulty_tensor,
                max_steps=args.n_bars * (R * meter + 1) + 8,
                meter=meter,
                band=band,
                enc_band=enc_band,
                bar_slots=bar_slots,
                max_bars=len(bar_slots),
            )
            collect(from_ids(heads, states), start)
            print("  bar {:5d}  notes {}".format(start, len(notes)))

    text = replace_hitobjects(
        osu_path.read_text(encoding="utf-8-sig"),
        notes_to_hitobject_lines(notes, schedule),
    )
    text = strip_online_ids(text)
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

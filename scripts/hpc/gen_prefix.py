#!/usr/bin/env python3
"""Generate self-prefix training material for the plan-conditioned decoder.

Runs the current checkpoint on training songs, saves the token stream it actually produces, and
the metadata needed to cut it at a bar boundary during training. No .osu is written: the training
script only needs (heads, states) and the song's gold stream. The plan is predicted from the gold
audio for this song, exactly as generation will condition the decoder.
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
from vc4k.samples import (
    find_charts,
    parse_stem_strides,
    read_difficulty,
    select_charts,
    set_key,
)
from vc4k.timing import TimingSchedule
from vc4k.train import build_model, resolve_device

EXCLUDE = ("1072867,1128596,1307846,1347618,1359424,1386965,1429714,1557840,1602476,1638216,"
           "1677199,1736080,1921040,1925249,1961221,1984411,2019520,2021201,2163301,2170099,"
           "2347454,272785,415886,424743,434405,587439,598277,642016,829383,928232")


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--songs", default="",
                        help="comma-separated sample folder names; skips the full-corpus scan")
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--plan-gain", type=float, default=1.0,
                        help="scale the predicted plan before decoding; 0 is plan-free")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = build(args.ckpt, device)
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root = Path(args.data_root)
    if args.songs:
        # A debug run must not pay for find_charts() over the 16k-chart corpus on the HDD.
        names = [name.strip() for name in args.songs.split(",") if name.strip()]
        charts = []
        for name in names:
            folder = root / name
            osu = sorted(folder.glob("*.osu"))
            if not osu:
                raise SystemExit("no .osu under " + str(folder))
            charts.append((folder, osu[0], None))
        charts = charts[: args.count]
    else:
        excluded = {s.strip() for s in EXCLUDE.split(",") if s.strip()}
        charts = [c for c in find_charts(root) if set_key(c[0]) not in excluded]
        charts = select_charts(charts, top_n=0, rank_by="playcount")
        random.Random(0).shuffle(charts)
        charts = charts[: args.count]
    print("self-prefix songs", len(charts), flush=True)

    for folder, osu_path, _audio in charts:
        song = folder.name
        cached = Path(args.cache) / (song + ".npy")
        if not cached.exists():
            print("  skip", song, "no mel cache", flush=True)
            continue
        try:
            beatmap = load(osu_path)
            schedule = TimingSchedule.from_beatmap(beatmap)
            mel = np.load(cached)
            difficulty = read_difficulty(folder)
            example = whole_song_example(
                beatmap, schedule, mel, difficulty=difficulty, window="audio")
            mel_t = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
            diff_t = torch.tensor([[example.difficulty]], dtype=torch.float32, device=device)
            with torch.no_grad():
                memory = model.encode(mel_t, diff_t, enc_band=enc_band, meter=example.meter,
                                      bar_slots=example.bar_slots)
                plan = (model.predict_plan(memory, example.bar_slots)
                        if model.plan_window_bars > 0 else None)
                heads, states = model.generate(
                    mel_t, diff_t, bars=example.n_bars, meter=example.meter, band=band,
                    enc_band=enc_band, bar_slots=example.bar_slots, temperature=1.0, top_k=0,
                    seed=args.seed, max_hold_beats=32.0, guard_report=[], plan=plan,
                    plan_gain=args.plan_gain, struct_bias=0.0)
            np.savez_compressed(
                out_dir / (song + ".npz"), heads=np.asarray(heads, dtype=np.int32),
                states=np.asarray(states, dtype=np.int8), meter=example.meter,
                bars=example.n_bars, difficulty=float(difficulty),
                plan_gain=float(args.plan_gain))
            print("  {:24s} bars {:3d} rows {:5d}".format(
                song, example.n_bars, sum(1 for h in heads if h != 0)), flush=True)
        except Exception as error:
            print("  skip", song, str(error)[:120], flush=True)
            continue
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

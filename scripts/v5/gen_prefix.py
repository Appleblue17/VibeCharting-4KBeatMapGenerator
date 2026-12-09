#!/usr/bin/env python3
"""Generate v5 self-prefix token streams for Stage 3 DAgger."""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vc4k.dataset import whole_song_example
from vc4k.osu import load
from vc4k.samples import find_charts, read_difficulty, set_key
from vc4k.timing import TimingSchedule
from vc4k.train import resolve_device
from generate import build_model

EXCLUDE = ("1072867,1128596,1307846,1347618,1359424,1386965,1429714,1557840,1602476,1638216,"
           "1677199,1736080,1921040,1925249,1961221,1984411,2019520,2021201,2163301,2170099,"
           "2347454,272785,415886,424743,434405,587439,598277,642016,829383,928232")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--plan-gain", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("--shard must be in [0, --shards)")
    device = resolve_device(args.device)
    model, config = build_model(args.ckpt, device)
    model.eval()
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    charts = [c for c in find_charts(Path(args.data_root), require_audio=False)
              if set_key(c[0]) not in set(EXCLUDE.split(","))]
    random.Random(args.seed).shuffle(charts)
    charts = charts[: args.count][args.shard::args.shards]
    print(f"shard {args.shard}/{args.shards}: {len(charts)} songs", flush=True)
    for folder, osu_path, _audio in charts:
        song = folder.name
        cached = Path(args.cache) / (song + ".npy")
        if not cached.exists():
            print("skip", song, "no mel", flush=True)
            continue
        try:
            beatmap = load(osu_path)
            schedule = TimingSchedule.from_beatmap(beatmap)
            mel = np.load(cached)
            example = whole_song_example(
                beatmap, schedule, mel, difficulty=read_difficulty(folder), window="audio",
            )
            mel_t = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
            diff_t = torch.tensor([[example.difficulty]], dtype=torch.float32, device=device)
            with torch.no_grad():
                heads, states = model.generate(
                    mel_t, diff_t, bars=len(example.bar_slots), meter=example.meter,
                    band=band, enc_band=enc_band, bar_slots=example.bar_slots,
                    temperature=args.temperature, seed=args.seed, max_hold_beats=32.0,
                    plan_gain=args.plan_gain,
                )
            np.savez_compressed(
                out_dir / (song + ".npz"),
                heads=np.asarray(heads, dtype=np.int32),
                states=np.asarray(states, dtype=np.int8),
                meter=example.meter, bars=len(example.bar_slots),
                difficulty=float(example.difficulty), plan_gain=float(args.plan_gain),
            )
            print(f"  {song:24s} bars {len(example.bar_slots):3d} rows {sum(1 for h in heads if h != 0)}",
                  flush=True)
        except Exception as error:
            print("skip", song, str(error)[:140], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
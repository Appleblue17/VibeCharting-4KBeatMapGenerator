#!/usr/bin/env python3
"""Precompute the beat-aligned log-Mel cache for the first N charts.

The trainer builds this cache lazily, which costs ~1-2 s per chart on the compute nodes. Running it
as a CPU job before a GPU run lets the GPU start training immediately and reuses the same cache.

    python scripts/cache_mel.py --data data/vc4k/samples --cache data/vc4k/mel --limit 5000
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from vc4k.audio import log_mel_for_song
from vc4k.osu import load
from vc4k.samples import find_charts
from vc4k.timing import TimingSchedule, has_sane_timing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0,
                        help="must match the trainer's --seed for the same --limit subset")
    args = parser.parse_args()

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    charts = [c for c in find_charts(Path(args.data)) if c[1].stat().st_size > 0]
    if args.limit is not None:
        random.Random(args.seed).shuffle(charts)
        charts = charts[: args.limit]
    done = skipped = failed = 0
    began = time.time()
    for index, (folder, osu_path, audio) in enumerate(charts):
        path = cache / (folder.name + ".npy")
        if path.exists():
            skipped += 1
            continue
        try:
            beatmap = load(osu_path)
            schedule = TimingSchedule.from_beatmap(beatmap)
            if not has_sane_timing(schedule):
                failed += 1
                continue
            mel, _ = log_mel_for_song(audio, schedule)
            np.save(path, mel)
            done += 1
        except Exception as error:
            failed += 1
            print("  skip {}: {}".format(folder.name, str(error)[:100]), flush=True)
        if (index + 1) % 200 == 0:
            print("  {}/{}  cached {} skipped {} failed {}  ({:.0f}s)".format(
                index + 1, len(charts), done, skipped, failed, time.time() - began), flush=True)
    print("cached {} skipped {} failed {} of {} in {:.0f}s".format(
        done, skipped, failed, len(charts), time.time() - began))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

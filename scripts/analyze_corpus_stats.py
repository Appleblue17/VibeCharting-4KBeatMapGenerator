"""Per-chart corpus statistics and 1/48-grid residual check.

Regenerates the numbers cited in docs/DEVELOPMENT-LOG.md:
  - decoder rows / bars / rows-per-bar per chart;
  - audio frames at 1/48 beat and encoder token counts after a 4x / 8x stem;
  - deviation of note and hold-end times from the nearest 1/48 slot (ms and slots).

Usage:
    PYTHONPATH=src python scripts/analyze_corpus_stats.py [DIR ...]
"""
from __future__ import annotations

import argparse
import glob
import statistics
from pathlib import Path

from vc4k import osu as O
from vc4k.timing import TimingSchedule

R = 48  # positions per beat
STEMS = (4, 8)  # conv-stem downsampling factors


def analyze(path: str) -> dict | None:
    bm = O.load(path)
    if not bm.is_mania or bm.keycount != 4 or not bm.hit_objects:
        return None
    schedule = TimingSchedule.from_beatmap(bm)

    rows = set()
    resid_ms: list[float] = []
    resid_slot: list[float] = []
    for obj in bm.hit_objects:
        times = [obj.time] + ([obj.end_time] if obj.end_time is not None else [])
        for t in times:
            beat = schedule.beat_at(t)
            beat48 = beat * R
            slot = round(beat48)
            resid_ms.append(abs(t - schedule.time_at(slot / R)))
            resid_slot.append(abs(beat48 - slot))
            bar, beat_in_bar = schedule.bar_and_beat(beat)
            rows.add((bar, round(beat_in_bar * R)))

    bars = max(b for b, _ in rows) + 1
    total_beats = schedule.beat_at(bm.hit_objects[-1].time)
    frames = int(R * total_beats)
    return {
        "name": Path(path).parent.name,
        "notes": len(bm.hit_objects),
        "rows": len(rows),
        "bars": bars,
        "frames": frames,
        "tokens": {stem: frames // stem for stem in STEMS},
        "resid_ms_max": max(resid_ms),
        "resid_ms_median": statistics.median(resid_ms),
        "resid_ms_over_1": sum(1 for r in resid_ms if r > 1.0),
        "resid_slot_over_quarter": sum(1 for r in resid_slot if r > 0.25),
        "n_times": len(resid_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="*", help="directories to scan recursively for *.osu")
    args = parser.parse_args()
    dirs = args.dirs or ["data/goct_samples"]

    paths: list[str] = []
    for d in dirs:
        paths.extend(sorted(glob.glob(str(Path(d) / "**" / "*.osu"), recursive=True)))
    if not paths:
        raise SystemExit("no .osu files under " + ", ".join(dirs))

    stats = [s for s in (analyze(p) for p in paths) if s is not None]
    print("name                             notes   rows  bars row/bar  aframes   t@4x   t@8x")
    for s in stats:
        print(f"{s['name']:32s} {s['notes']:6d} {s['rows']:6d} {s['bars']:5d} "
              f"{s['rows'] / max(s['bars'], 1):7.1f} {s['frames']:8d} "
              f"{s['tokens'][4]:6d} {s['tokens'][8]:6d}")

    n_times = sum(s["n_times"] for s in stats)
    print()
    print(f"grid residual over {n_times} note/hold-end times:")
    print(f"  max {max(s['resid_ms_max'] for s in stats):.4f} ms, "
          f"median {statistics.median([s['resid_ms_median'] for s in stats]):.4f} ms")
    print(f"  > 1.0 ms: {sum(s['resid_ms_over_1'] for s in stats)}, "
          f"> 1/4 slot: {sum(s['resid_slot_over_quarter'] for s in stats)}")


if __name__ == "__main__":
    main()
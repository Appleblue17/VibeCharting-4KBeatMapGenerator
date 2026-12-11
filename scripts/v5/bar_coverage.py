#!/usr/bin/env python3
"""Per-bar tail coverage diagnostics for 4K mania charts."""
from __future__ import annotations

import collections
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vc4k.osu import load
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import R, bar_pos


def chart_stats(path: Path) -> dict:
    bm = load(path)
    sched = TimingSchedule.from_beatmap(bm)
    bars: dict[int, list[int]] = collections.defaultdict(list)
    for obj in bm.hit_objects:
        bar, pos = bar_pos(sched, obj.time)
        bars[bar].append(pos)
    lo, hi = min(bars), max(bars)
    total = hi - lo + 1
    ends = []
    for bar in range(lo, hi + 1):
        positions = bars.get(bar)
        if not positions:
            continue
        span = sched.meter_of_bar(bar) * R
        ends.append(max(positions) / span)
    return {
        "bars": total,
        "missing": total - len(bars),
        "notes": len(bm.hit_objects),
        "lt25": sum(e < .25 for e in ends) / len(ends),
        "lt50": sum(e < .5 for e in ends) / len(ends),
        "lt75": sum(e < .75 for e in ends) / len(ends),
        "mean": statistics.mean(ends),
    }


def main() -> int:
    for name in sys.argv[1:]:
        s = chart_stats(Path(name))
        print("{:60s} notes={:5d} bars={:3d} missing={:3d} lt25={:.3f} lt50={:.3f} lt75={:.3f} mean={:.3f}".format(
            name, s["notes"], s["bars"], s["missing"], s["lt25"], s["lt50"], s["lt75"], s["mean"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

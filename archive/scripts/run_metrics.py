"""Pooled alternation-run metrics for a set of charts (band-width probe).

For each label=glob group it reports how often the left/right pair-alternation figure is used and
whether it sits in build-ups, i.e. whether the note density rises across the run:

  pair%      share of rows that are an exact {0,1} or {2,3} chord
  runs>=8/ch  long runs per chart
  %rows>=8   share of rows inside a run of length >= 8
  max run    longest alternating run
  build up%  of runs >= 8, share where density rises across the run

Usage: python scripts/run_metrics.py human='data/vc4k/samples/*/*.osu' v2_16='.../*.osu'
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def rows_with_time(path):
    from vc4k.osu import load
    from vc4k.timing import TimingSchedule

    beatmap = load(path)
    schedule = TimingSchedule.from_beatmap(beatmap)
    by_time = {}
    for obj in beatmap.hit_objects:
        by_time.setdefault(round(obj.time, 3), set()).add(beatmap.column_of(obj))
    return [(schedule.beat_at(t) * 48.0, by_time[t]) for t in sorted(by_time)]


def runs(items):
    """Maximal alternating left/right pair runs, as lists of row indices."""
    out, current = [], []
    for i, (_, columns) in enumerate(items):
        kind = "L" if columns == {0, 1} else ("R" if columns == {2, 3} else ".")
        if kind in "LR":
            if current and kind != current[-1][1]:
                current.append((i, kind))
            elif current:
                if len(current) > 1:
                    out.append(current)
                current = [(i, kind)]
            else:
                current = [(i, kind)]
        else:
            if len(current) > 1:
                out.append(current)
            current = []
    if len(current) > 1:
        out.append(current)
    return out


def analyze(files):
    charts = rows_total = pair_rows = long_runs = rows_long = longest = 0
    build = []
    for path in files:
        items = rows_with_time(path)
        if len(items) < 50:
            continue
        charts += 1
        rows_total += len(items)
        pair_rows += sum(1 for _, c in items if c == {0, 1} or c == {2, 3})
        for run in runs(items):
            longest = max(longest, len(run))
            if len(run) >= 8:
                long_runs += 1
                rows_long += len(run)
                first, last = run[0][0], run[-1][0]
                before = items[max(0, first - 8):first]
                during = items[first:last + 1]
                span_before = items[first][0] - before[0][0] if len(before) > 1 else 0
                span_during = during[-1][0] - during[0][0] if len(during) > 1 else 0
                if span_before > 0 and span_during > 0:
                    build.append((len(before) / span_before, len(during) / span_during))
    rising = np.mean([1.0 if d > b else 0.0 for b, d in build]) if build else float("nan")
    return dict(charts=charts, rows=rows_total,
                pair=pair_rows / max(rows_total, 1),
                per_chart=long_runs / max(charts, 1),
                pct_rows=100.0 * rows_long / max(rows_total, 1),
                longest=longest, rising=100.0 * rising)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("groups", nargs="+", help="label=glob")
    args = parser.parse_args()
    print("%-10s %6s %7s %7s %11s %9s %7s %9s" % (
        "group", "charts", "rows", "pair%", "runs>=8/ch", "%rows>=8", "maxrun", "build-up%"))
    for spec in args.groups:
        label, pattern = spec.split("=", 1)
        files = sorted(glob.glob(pattern))
        if not files:
            print("%-10s MISSING %s" % (label, pattern))
            continue
        m = analyze(files)
        print("%-10s %6d %7d %6.3f %10.2f %8.2f%% %7d %8.1f%%" % (
            label, m["charts"], m["rows"], m["pair"], m["per_chart"],
            m["pct_rows"], m["longest"], m["rising"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Burst/jack density diagnostic: is a chart's extra density musical pattern or noise?

The star-rating drift comes from rows per bar, but the *feel* comes from how those rows cluster.
This reads one or more .osu charts (generated next to human) and prints, per chart:

  rows/bar     overall row density;
  max/beat     most rows inside any single beat (a burst within one beat);
  max/half     most rows inside any half beat (an eighth note);
  run<=3sl     longest run of rows with consecutive gaps <= 3 slots = 1/16 beat = a 64th note;
  run<=6sl     same with gaps <= 6 slots = 1/8 beat = a 32nd note;
  jack<=12sl   longest same-column run with gaps <= 12 slots = 1/4 beat = a 16th note;
  min gap      smallest gap between consecutive rows, in beats.

All names are in 1/48-beat slots, because osu editor snap names and note names disagree by a factor:
osu "1/8" is 1/8 of a beat (6 slots, a 32nd note), while an eighth note is 1/2 beat (24 slots).

A human chart and a chaotic generation usually have similar rows/bar but differ sharply in max/beat,
run 1/16 and jack: the generation stacks rows the grid allows instead of following onsets.

Diagnostic only: no loss, no model. A trailing "mean" line summarises all files.

Usage: python scripts/density_report.py data/vc4k/osz_review3/*.osu
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from vc4k.audio import R
from vc4k.osu import load, parse
from vc4k.timing import TimingSchedule


def load_chart(path: str | Path):
    """Read a .osu, or the first .osu inside a .osz archive (as generate.py writes them)."""
    path = Path(path)
    if path.suffix.lower() == ".osz":
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.lower().endswith(".osu"))
            return parse(archive.read(name).decode("utf-8-sig", "replace"))
    return load(path)


def _max_in_window(slots: np.ndarray, width: int) -> int:
    """Most values of a sorted slot array inside any window of `width` slots."""
    best = 0
    left = 0
    for right in range(len(slots)):
        while slots[right] - slots[left] >= width:
            left += 1
        best = max(best, right - left + 1)
    return best


def _longest_run(slots: np.ndarray, max_gap: int) -> int:
    """Longest run of consecutive sorted slots whose gaps are all <= max_gap."""
    if len(slots) == 0:
        return 0
    best = run = 1
    for previous, current in zip(slots, slots[1:]):
        run = run + 1 if current - previous <= max_gap else 1
        best = max(best, run)
    return best


def metrics(path: str | Path) -> dict | None:
    """Density and clustering metrics for one chart, or None when it has no notes."""
    beatmap = load_chart(path)
    if not beatmap.hit_objects:
        return None
    schedule = TimingSchedule.from_beatmap(beatmap)
    beats = np.array([schedule.beat_at(obj.time) for obj in beatmap.hit_objects])
    slots = np.rint(beats * R).astype(np.int64)
    bars = np.array([schedule.bar_and_beat(beat)[0] for beat in beats])
    rows = np.unique(slots)
    n_bars = int(bars.max() - bars.min() + 1)
    gaps = np.diff(rows)
    # Same-column runs: group each column's notes and measure consecutive hits.
    column_ids = np.array([beatmap.column_of(obj) for obj in beatmap.hit_objects])
    columns = [np.unique(slots[column_ids == column]) for column in range(4)]
    return {
        "notes": len(beatmap.hit_objects),
        "rows": len(rows),
        "bars": max(n_bars, 1),
        "rows_per_bar": len(rows) / max(n_bars, 1),
        "max_per_beat": _max_in_window(rows, R),
        "max_per_8th": _max_in_window(rows, R // 2),
        "run_16th": _longest_run(rows, 3),
        "run_8th": _longest_run(rows, 6),
        "jack_quarter": max(_longest_run(col, 12) for col in columns),
        "min_gap": float(gaps.min()) / R if len(gaps) else 0.0,
    }


HEADER = ("%-34s %6s %6s %7s %8s %8s %7s %7s %9s %8s" % (
    "chart", "notes", "rows", "rows/bar", "max/beat", "max/half", "run<=3sl", "run<=6sl",
    "jack<=12sl", "min gap"))


def line(name: str, m: dict) -> str:
    return ("%-34s %6d %6d %7.2f %8d %8d %7d %7d %9d %8.3f" % (
        name[:34], m["notes"], m["rows"], m["rows_per_bar"], m["max_per_beat"],
        m["max_per_8th"], m["run_16th"], m["run_8th"], m["jack_quarter"], m["min_gap"]))


def main() -> int:
    paths = []
    for argument in sys.argv[1:]:
        candidate = Path(argument)
        if candidate.is_dir():
            paths.extend(sorted(candidate.glob("*.osu")) + sorted(candidate.glob("*.osz")))
        else:
            paths.append(candidate)
    if not paths:
        paths = sorted(Path("data/vc4k/osz_review3").glob("*.osz"))
    print(HEADER)
    collected = []
    for path in paths:
        try:
            m = metrics(path)
        except Exception as error:  # noqa: BLE001 - diagnostics only
            print("ERR", path, repr(error)[:100])
            continue
        if m is None:
            continue
        collected.append(m)
        print(line(Path(path).name, m))
    if collected:
        mean = {key: float(np.mean([m[key] for m in collected])) for key in collected[0]}
        print(line("MEAN ({} charts)".format(len(collected)), mean))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Are high-difficulty human charts less music-aligned and more pattern-dense?

For a difficulty-stratified sample of human charts this prints, per bin:
  rows/bar     row density;
  notes/row    chord density (human ~1.2-1.5, generated formal3 ~1.6-2.0);
  jack_frac    share of notes whose previous same-column note is <= 1/4 beat earlier;
  onset_pct    mean percentile of the row slots in the song positive log-mel flux distribution
               (0.5 = random, higher = rows sit on energy rises);
  top25        fraction of rows in the top quartile of that flux distribution.

It reuses the cached beat-aligned mel, so it is a fast CPU pass. Point it at generated .osu to
compare a model against the human bins.

Usage: python scripts/pattern_report.py --samples-per-bin 60
       python scripts/pattern_report.py --chart data/vc4k/out/diffcheck_*.osu
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from vc4k.audio import R
from vc4k.osu import load
from vc4k.samples import find_charts, read_difficulty
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import bar_pos

BINS = ((0.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 8.0), (8.0, 99.0))


def flux_percentile(mel: np.ndarray) -> np.ndarray:
    """Rank of each slot's positive mel flux in the song, as a percentile (0..1)."""
    flux = np.maximum(0.0, np.diff(mel.astype(np.float64), axis=0)).mean(axis=1)
    return flux


def chart_metrics(beatmap, schedule: TimingSchedule, mel: np.ndarray) -> dict | None:
    """Density, chord, jack and onset-alignment metrics for one parsed chart."""
    if not beatmap.hit_objects or mel is None or len(mel) < 2:
        return None
    flux = flux_percentile(mel)
    order = np.sort(flux)
    slots, columns, bars, hold_lengths = [], [], [], []
    for obj in beatmap.hit_objects:
        if obj.is_hold and obj.end_time and obj.end_time > obj.time:
            hold_lengths.append(schedule.beat_at(obj.end_time) - schedule.beat_at(obj.time))
        bar, pos = bar_pos(schedule, obj.time)
        slot = int(round(schedule.bar_start_beat(bar) * R)) + pos
        if 0 <= slot < len(flux) + 1:
            slots.append(slot)
            columns.append(beatmap.column_of(obj))
            bars.append(bar)
    if not slots:
        return None
    slots = np.array(slots); columns = np.array(columns); bars = np.array(bars)
    rows = np.unique(slots)
    n_bars = max(int(bars.max() - bars.min() + 1), 1)
    flux_at = flux[np.clip(rows - 1, 0, len(flux) - 1)]
    rank = np.searchsorted(order, flux_at, side="right") / len(order)
    # Jack: same column, consecutive notes within a quarter beat.
    jack = 0
    for column in range(4):
        own = np.sort(slots[columns == column])
        jack += int((np.diff(own) <= 12).sum())
    return {
        "n": 1,
        "notes": len(slots),
        "rows": len(rows),
        "rows_per_bar": len(rows) / n_bars,
        "notes_per_row": len(slots) / len(rows),
        "jack_frac": jack / len(slots),
        "hold_frac": len(hold_lengths) / len(slots),
        "max_hold": max(hold_lengths) if hold_lengths else 0.0,
        "onset_pct": float(rank.mean()),
        "top25": float((rank >= 0.75).mean()),
    }


def summarize(metrics: dict) -> str:
    return ("n %4d  rows/bar %6.2f  notes/row %5.2f  jack_frac %5.3f  hold_frac %5.3f  "
            "max_hold %5.1f  onset_pct %5.3f  top25 %5.3f"
            % (metrics["n"], metrics["rows_per_bar"], metrics["notes_per_row"],
               metrics["jack_frac"], metrics["hold_frac"], metrics["max_hold"],
               metrics["onset_pct"], metrics["top25"]))


def aggregate(rows: list[dict]) -> dict:
    keys = ("rows_per_bar", "notes_per_row", "jack_frac", "hold_frac", "max_hold",
            "onset_pct", "top25")
    out = {"n": len(rows)}
    for key in keys:
        out[key] = float(np.mean([row[key] for row in rows])) if rows else 0.0
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--samples-per-bin", type=int, default=60)
    parser.add_argument("--chart", nargs="*", default=None,
                        help="instead of the corpus, score these .osu/.osz files")
    args = parser.parse_args()

    from density_report import load_chart  # reuse the .osu/.osz reader

    if args.chart:
        for path in args.chart:
            beatmap = load_chart(path)
            schedule = TimingSchedule.from_beatmap(beatmap)
            folder = None
            for candidate in find_charts(Path(args.data)):
                if candidate[0].name.split("_", 1)[1] in Path(path).name:
                    folder = Path(args.cache) / (candidate[0].name + ".npy")
                    break
            mel = np.load(folder) if folder and folder.exists() else None
            if mel is None:
                print("no cached mel for", path); continue
            metrics = chart_metrics(beatmap, schedule, mel)
            if metrics:
                print("%-40s %s" % (Path(path).name[:40], summarize(metrics)))
        return 0

    by_bin: list[list[dict]] = [[] for _ in BINS]
    charts = [c for c in find_charts(Path(args.data)) if c[1].stat().st_size > 0]
    # Deterministic stride over the sorted list so each bin is sampled across the corpus.
    stride = max(1, len(charts) // (args.samples_per_bin * len(BINS)))
    for folder, osu_path, _ in charts[::stride]:
        difficulty = read_difficulty(folder)
        index = next((i for i, (lo, hi) in enumerate(BINS) if lo <= difficulty < hi), None)
        if index is None or len(by_bin[index]) >= args.samples_per_bin:
            continue
        cache = Path(args.cache) / (folder.name + ".npy")
        if not cache.exists():
            continue
        try:
            beatmap = load(osu_path)
            schedule = TimingSchedule.from_beatmap(beatmap)
            metrics = chart_metrics(beatmap, schedule, np.load(cache))
        except Exception:  # noqa: BLE001 - diagnostics only
            continue
        if metrics:
            by_bin[index].append(metrics)
        if all(len(bucket) >= args.samples_per_bin for bucket in by_bin):
            break

    print("%-10s %s" % ("bin", "metrics"))
    for (lo, hi), bucket in zip(BINS, by_bin):
        if bucket:
            print("[%4.1f,%4.1f) %s" % (lo, hi, summarize(aggregate(bucket))))
    print("ALL        %s" % summarize(aggregate([m for bucket in by_bin for m in bucket])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

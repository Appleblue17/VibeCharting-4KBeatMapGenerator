#!/usr/bin/env python3
"""Pick the worst generated prefix per song from one or more failure censuses.

Each census directory holds ``seed<N>/<song>.npz`` token streams produced by a checkpoint.  The
self-prefix trainer wants exactly one ``<song>.npz`` per song, so this ranks all seeds/models for a
song with the same repetition detectors used by the audit (tiered tandem loops + identical-row
runs), copies the worst chart to the output pool, and records the ranking in ``summary.json``.

    PYTHONPATH=src python scripts/hpc/build_census_pool.py \
        --census ~/vc4k_test/census_prefix_v4a15 --census ~/vc4k_test/census_prefix \
        --songs-file ~/vc4k_test/census_songs.txt --out ~/vc4k_test/census_hard
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from vc4k.dataset import bar_slot_spans, first_bar_of
from vc4k.osu import load
from vc4k.repetition import identical_runs, loop_repeats, token_row_tokens
from vc4k.timing import TimingSchedule


def chart_stats(npz: Path, data_root: Path, min_ident: int = 8) -> dict:
    data = np.load(npz)
    song = npz.stem
    beatmap = load(sorted((data_root / song).glob("*.osu"))[0])
    schedule = TimingSchedule.from_beatmap(beatmap)
    first = first_bar_of(beatmap, schedule)
    bars = int(data["bars"])
    spans = bar_slot_spans(schedule, first, first + bars - 1)
    rows, _ = token_row_tokens(data["heads"], data["states"], spans, int(data["meter"]))
    runs = identical_runs(rows, min_len=min_ident)
    ident = max((run.length for run in runs), default=0)
    repeats = loop_repeats(rows)
    coverage = max((repeat.coverage for repeat in repeats), default=0.0)
    return {
        "model": npz.parent.parent.name,
        "seed": npz.parent.name,
        "ident_run": int(ident),
        "loops": len(repeats),
        "loop_coverage": round(float(coverage), 4),
        "rows": len(rows),
        "bars": bars,
    }


def rank_key(stats: dict, min_ident: int = 8) -> tuple:
    # Rank by the larger failure: a long identical run or a tiered tandem loop.  A loop counts as
    # at least ``min_ident`` so it is never discarded just because its chart has no ident run, but
    # a 117-row ident run still beats a one-loop chart with no ident run.
    severity = max(stats["ident_run"], min_ident if stats["loops"] > 0 else 0)
    return (severity, stats["loops"] > 0, stats["loop_coverage"], stats["ident_run"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", action="append", required=True,
                        help="census root containing seed*/<song>.npz; repeatable")
    parser.add_argument("--songs-file", required=True,
                        help="comma- or newline-separated song folder names")
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-ident", type=int, default=8,
                        help="identical-run length that counts as a failure in the report")
    args = parser.parse_args()

    raw = Path(args.songs_file).read_text().replace(",", " ").split()
    songs = list(dict.fromkeys(raw))
    data_root = Path(args.data_root)
    roots = [Path(root).expanduser() for root in args.census]
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    summary = []
    for song in songs:
        candidates = []
        for root in roots:
            for npz in sorted(root.glob("seed*/" + song + ".npz")):
                stats = chart_stats(npz, data_root, args.min_ident)
                stats["source"] = str(npz)
                candidates.append((npz, stats))
        if not candidates:
            print("missing", song)
            continue
        chosen, best = max(candidates, key=lambda item: rank_key(item[1], args.min_ident))
        shutil.copyfile(chosen, out / (song + ".npz"))
        row = {"song": song, **best,
               "candidates": [item[1] for item in candidates]}
        summary.append(row)
        print("%-18s %-20s %-6s ident=%3d loops=%d cov=%.2f  (of %d)"
              % (song, best["model"], best["seed"], best["ident_run"],
                 best["loops"], best["loop_coverage"], len(candidates)))

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    failed_ident = [row for row in summary if row["ident_run"] >= args.min_ident]
    failed_loops = [row for row in summary if row["loops"] > 0]
    print("\npool %d songs; ident>=%d %d; tiered loops %d; max ident %d"
          % (len(summary), args.min_ident, len(failed_ident), len(failed_loops),
             max((row["ident_run"] for row in summary), default=0)))
    print("distinct songs with a failure:",
          len({row["song"] for row in failed_ident + failed_loops}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

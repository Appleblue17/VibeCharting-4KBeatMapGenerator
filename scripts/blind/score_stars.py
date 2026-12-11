#!/usr/bin/env python3
"""Score human/ours/mapper charts with osu star (rosu-pp)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rosu_pp_py import Beatmap, Difficulty


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="exports/blind_v5")
    parser.add_argument("--out", default="exports/blind_v5/stars.csv")
    args = parser.parse_args()
    root = Path(args.root)
    rows = []
    for source in ("human", "ours", "mapper"):
        base = root / source
        if not base.exists():
            continue
        for chart in sorted(base.glob("*/*.osu")):
            value = float(Difficulty().calculate(Beatmap(path=str(chart))).stars)
            rows.append((source, chart.parent.name, value))
    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "song", "stars"])
        writer.writerows(rows)
    print("wrote", out, "rows", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

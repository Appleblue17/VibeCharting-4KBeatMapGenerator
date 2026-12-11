#!/usr/bin/env python3
"""Merge osu star and Etterna Overall into one difficulty table."""
from __future__ import annotations

import csv
from pathlib import Path


def read_csv(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {(row["source"], row["song"]): row for row in csv.DictReader(handle)}


def main() -> int:
    root = Path("exports/blind_v5")
    stars = read_csv(root / "stars.csv")
    msd = read_csv(root / "msd.csv")
    out = root / "difficulty.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "song", "stars", "msd_overall"])
        for key in sorted(stars):
            writer.writerow([key[0], key[1], stars[key]["stars"], msd.get(key, {}).get("Overall", "")])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

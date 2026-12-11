#!/usr/bin/env python3
"""Score every A/B/C chart in the blind packages (osu star)."""
from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

from rosu_pp_py import Beatmap, Difficulty


def stars(path: Path) -> float:
    return float(Difficulty().calculate(Beatmap(path=str(path))).stars)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packages", default="exports/blind_v5/packages")
    parser.add_argument("--out", default="exports/blind_v5/difficulty.csv")
    args = parser.parse_args()
    packages = Path(args.packages)
    rows = []
    for archive_path in sorted(packages.glob("*.osz")):
        with zipfile.ZipFile(archive_path) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith(".osu")):
                with tempfile.NamedTemporaryFile(suffix=".osu", delete=False) as handle:
                    handle.write(archive.read(name))
                    path = Path(handle.name)
                try:
                    rows.append((archive_path.stem, Path(name).stem, stars(path)))
                finally:
                    path.unlink(missing_ok=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("song,label,stars\n" + "".join(
        f"{song},{label},{value:.3f}\n" for song, label, value in rows
    ), encoding="utf-8")
    print("wrote", out, "rows", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

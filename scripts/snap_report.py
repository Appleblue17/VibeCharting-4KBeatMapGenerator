#!/usr/bin/env python3
"""Safety check: do chart notes land on legal osu snap times? (diagnostic only, not a loss)

The tokenizer grid is 1/48 beat. osu! snaps are 1/1..1/16 and 1/3,1/6,1/12 of a beat, i.e. within-beat
offsets that are multiples of 3 (1/16-beat / 64th grid) or 4 (1/12-beat triplet grid). Any other offset
corresponds to no osu snap and should essentially never appear in a real chart.

A chart can carry a constant grid phase when a redundant timing point is not beat-aligned (Realize has
one, ~2 slots early), so the report also searches the best global phase and reports the off-grid rate
after removing it. Genuinely random 1/48 times cannot be fixed by a phase shift.

Usage: python scripts/snap_report.py chart1.osu chart2.osu ...
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from vc4k.audio import R
from vc4k.osu import load
from vc4k.timing import TimingSchedule

ALLOWED = np.array(sorted({m for m in range(R) if m % 3 == 0 or m % 4 == 0}))


def offsets(path: str) -> np.ndarray:
    bm = load(Path(path))
    schedule = TimingSchedule.from_beatmap(bm)
    return np.array([int(round(schedule.beat_at(o.time) * R)) % R for o in bm.hit_objects])


def off_grid(offs: np.ndarray, shift: int) -> float:
    if len(offs) == 0:
        return 0.0
    return float((~np.isin((offs - shift) % R, ALLOWED)).mean())


def report(path: str) -> str:
    offs = offsets(path)
    fracs = [off_grid(offs, s) for s in range(R)]
    shift = int(np.argmin(fracs)) if offs.size else 0
    corrected = fracs[shift] if offs.size else 0.0
    resid = (offs - shift) % R
    bad = ~np.isin(resid, ALLOWED)
    examples = sorted(set(resid[bad].tolist()))[:10]
    return ("%-30s notes %5d  raw off-grid %5.1f%%  phase %2d  off-grid %5.1f%% (%4d)  residual %s"
            % (Path(path).name, len(offs), 100 * off_grid(offs, 0), shift, 100 * corrected,
               int(bad.sum()), examples))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            print(report(p))
        except Exception as error:  # noqa: BLE001 - diagnostics only
            print("ERR", p, repr(error)[:120])
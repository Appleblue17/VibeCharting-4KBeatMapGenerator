#!/usr/bin/env python3
"""Score existing .osu/.osz charts with the acceptance metrics, with no model decode.

The comparison with Mapperatorinator needs the *same* metric code applied to any chart file, not
just to our checkpoints. This reuses the exact functions audio_alignment_report.py uses (bar_energy,
rows_per_bar, corr, onset_ratio) so the numbers are directly comparable, and adds the hold summary
(pattern_report) so an abandoned hold is visible.

Usage:
  python scripts/score_chart.py --folder data/vc4k/samples/200552_475385 \
      mine=data/vc4k/out/guard_local_mh0.osu mapperator=data/vc4k/out/mapper.osu
  python scripts/score_chart.py --reference mine=out.osu   # folder matched from the file name
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import librosa
import numpy as np

from vc4k.audio import load_mono, log_mel_for_song, slot_times_ms
from vc4k.dataset import whole_song_example
from vc4k.rhythm import onset_slots
from vc4k.samples import find_audio, find_charts
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import from_ids

from audio_alignment_report import bar_energy, corr, onset_ratio, rows_per_bar
from density_report import load_chart
from pattern_report import chart_metrics


def match_folder(name: str, sample_root: Path):
    """The sample folder whose '<setid>_<bid>' appears in a chart file name."""
    for folder, _, _ in find_charts(sample_root):
        if folder.name in name or folder.name.split("_", 1)[0] + "_" in name:
            return folder
    return None


def score(name: str, path: Path, folder: Path, cache: Path, seed: int = 0) -> dict | None:
    beatmap = load_chart(path)
    if not beatmap.hit_objects:
        return None
    schedule = TimingSchedule.from_beatmap(beatmap)
    audio = find_audio(folder)
    cached = cache / (folder.name + ".npy")
    if cached.exists():
        mel = np.load(cached)
    else:
        mel, _ = log_mel_for_song(str(audio), schedule)
    example = whole_song_example(beatmap, schedule, mel, window="audio")
    energy = bar_energy(example.mel, example.bar_slots)
    y, sr = load_mono(str(audio), sr=22050)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
    onset_times = np.arange(len(env)) * 256.0 / sr * 1000.0
    total_slots = sum(example.bar_slots)
    slot_ms = slot_times_ms(schedule, total_slots)
    counts = rows_per_bar(example.head_ids, example.n_bars)
    slots = onset_slots(from_ids(example.head_ids, example.state_ids), example.bar_slots)
    times = np.array([slot_ms[min(s, len(slot_ms) - 1)] for s in slots], dtype=float)
    _, _, ratio = onset_ratio(times, onset_times, env, seed)
    quiet = energy <= np.quantile(energy, 0.1)
    quiet_rows = float(counts[quiet].sum() / max(1.0, counts.sum()))
    pattern = chart_metrics(beatmap, schedule, mel) or {}
    return {
        "name": name,
        "corr": corr(counts, energy),
        "ratio": ratio,
        "quiet": quiet_rows,
        "rows": int(counts.sum()),
        "notes": len(beatmap.hit_objects),
        "max_hold": float(pattern.get("max_hold", 0.0)),
        "hold_frac": float(pattern.get("hold_frac", 0.0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("charts", nargs="+", help="name=path, or a bare path")
    parser.add_argument("--samples", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--folder", default=None,
                        help="reference sample folder for every chart (else matched from the name)")
    parser.add_argument("--reference", action="store_true",
                        help="also score the folder's human .osu (the reference row)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sample_root = Path(args.samples)
    cache = Path(args.cache)
    print("%-26s %10s %7s %7s %7s %8s %9s" % (
        "chart", "corr", "ratio", "quiet", "rows", "notes", "max_hold"))
    for spec in args.charts:
        name, _, raw = spec.partition("=")
        if not raw:
            name, raw = Path(spec).stem, spec
        path = Path(raw)
        folder = Path(args.folder) if args.folder else match_folder(path.name, sample_root)
        if folder is None or not folder.exists():
            print("ERR %s: no sample folder (pass --folder)" % name)
            continue
        if args.reference:
            reference = sorted(folder.glob("*.osu"))[0]
            row = score("  ref:" + reference.name[:18], reference, folder, cache, args.seed)
            if row:
                print("%-26s %+10.2f %7.3f %6.1f%% %7d %8d %9.1f" % (
                    row["name"], row["corr"], row["ratio"], 100 * row["quiet"],
                    row["rows"], row["notes"], row["max_hold"]))
        row = score(name, path, folder, cache, args.seed)
        if row is None:
            print("ERR %s: empty chart" % name)
            continue
        print("%-26s %+10.2f %7.3f %6.1f%% %7d %8d %9.1f" % (
            row["name"], row["corr"], row["ratio"], 100 * row["quiet"],
            row["rows"], row["notes"], row["max_hold"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

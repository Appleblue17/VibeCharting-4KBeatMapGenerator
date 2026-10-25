#!/usr/bin/env python3
"""Chart *style* audit: jacks, rhythmic vocabulary, and pattern repetition.

pattern_report.py answers "is a chart music-aligned and dense". This answers the subjective
complaints: is the placement *repetitive/symmetric* like a human chart, is the rhythm confined
to the safe 8th-grid ("metronome"), and are there sudden same-column jacks.

Per chart it prints:

  rows/bar      row density (same as pattern_report);
  notes/row     chord density;
  jack<=12sl    share of notes whose previous same-column note is <= 1/4 beat earlier;
  beat/8th/16th/triplet/24th/32nd/finer
                share of notes on each rhythmic subdivision (R = 48 slots/beat);
  pos_ent       normalised entropy of the in-beat 48-way position histogram (1 = flat);
  gap8          share of consecutive row gaps that are a multiple of an 8th note;
  rep1/2/4      share of bars whose 16th-grid column-activity signature equals the bar 1/2/4 back
                (a direct proxy for the "similar or symmetrically repeated patterns" of a human).

Subdivisions: beat = 48, 8th = 24, 16th = 12, triplet-8th = 16, 24th = 8, 32nd = 6 slots.

Usage:
  python scripts/style_report.py --corpus --samples-per-bin 60
  python scripts/style_report.py --chart a.osu b.osz
  python scripts/style_report.py --pair-root DIR --songs s1 s2 ...   # human vs ours vs mapper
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
SUBDIV = ((48, "beat"), (24, "8th"), (12, "16th"), (16, "triplet"), (8, "24th"), (6, "32nd"))


def grid_class(pos: int) -> str:
    r = pos % 48
    for divisor, name in SUBDIV:
        if r % divisor == 0:
            return name
    return "finer"


def style_metrics(beatmap, schedule: TimingSchedule, mel: np.ndarray | None = None) -> dict | None:
    if not beatmap.hit_objects:
        return None
    slots, cols, bars, poss, s16 = [], [], [], [], []
    hold_beats = []
    for obj in beatmap.hit_objects:
        bar, pos = bar_pos(schedule, obj.time)
        beat = schedule.beat_at(obj.time)
        start = schedule.bar_start_beat(bar)
        slots.append(int(round(start * R)) + pos)
        cols.append(beatmap.column_of(obj))
        bars.append(bar)
        poss.append(pos)
        s16.append(int(round((beat - start) * 12)))
        if obj.end_time and obj.end_time > obj.time:
            hold_beats.append(schedule.beat_at(obj.end_time) - beat)
    if not slots:
        return None
    slots = np.asarray(slots); cols = np.asarray(cols); bars = np.asarray(bars)
    poss = np.asarray(poss); s16 = np.asarray(s16)
    n_bars = max(int(bars.max() - bars.min() + 1), 1)
    rows = np.unique(slots)

    jack = 0
    for column in range(4):
        own = np.sort(slots[cols == column])
        jack += int((np.diff(own) <= 12).sum())

    classes = {name: 0 for _, name in SUBDIV}
    classes["finer"] = 0
    for pos in poss:
        classes[grid_class(int(pos))] += 1
    n = len(slots)

    hist = np.bincount((poss % 48).astype(int), minlength=48).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    pos_ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(48))

    gaps = np.diff(rows)
    gap8 = float((gaps % 24 == 0).mean()) if gaps.size else 0.0
    vals, counts = np.unique(gaps, return_counts=True)
    gap_mode = float(counts.max() / gaps.size) if gaps.size else 0.0

    # Chord-shape entropy: each row's 4-key activity mask (1..15). A human chart reuses a small
    # vocabulary of shapes (single alternating taps, two-key chords); a chart that "randomly puts
    # the notes" spreads over all 15. Normalised by log(15).
    masks = {}
    for slot, col in zip(slots.tolist(), cols.tolist()):
        masks[slot] = masks.get(slot, 0) | (1 << col)
    mask_counts = np.bincount(np.fromiter(masks.values(), dtype=int, count=len(masks)), minlength=16)
    mask_p = mask_counts[1:] / max(mask_counts[1:].sum(), 1)
    mask_ent = float(-(mask_p[mask_p > 0] * np.log(mask_p[mask_p > 0])).sum() / np.log(15))

    n_slots = int(s16.max()) + 1
    sig = {}
    for bar, (b, s, c) in enumerate(zip(bars.tolist(), s16.tolist(), cols.tolist())):
        key = int(b)
        sig.setdefault(key, []).append((s, c))
    ordered_bars = sorted(sig)
    sig_tuples = []
    for b in ordered_bars:
        slot = [0] * n_slots
        for s, c in sig[b]:
            if 0 <= s < n_slots:
                slot[s] |= 1 << c
        sig_tuples.append(tuple(slot))

    def rep(lag):
        if len(sig_tuples) <= lag:
            return 0.0
        return float(np.mean([sig_tuples[i] == sig_tuples[i - lag]
                              for i in range(lag, len(sig_tuples))]))

    def near(lag, budget=2):
        if len(sig_tuples) <= lag:
            return 0.0
        out = []
        for i in range(lag, len(sig_tuples)):
            distance = sum((a ^ b).bit_count() for a, b in zip(sig_tuples[i], sig_tuples[i - lag]))
            out.append(distance <= budget)
        return float(np.mean(out))

    return {
        "notes": n, "rows": len(rows), "n_bars": n_bars,
        "rows_per_bar": len(rows) / n_bars, "notes_per_row": n / len(rows),
        "jack_frac": jack / n,
        "hold_frac": len(hold_beats) / n,
        "max_hold": max(hold_beats) if hold_beats else 0.0,
        "beat": classes["beat"] / n, "8th": classes["8th"] / n,
        "16th": classes["16th"] / n, "triplet": classes["triplet"] / n,
        "24th": classes["24th"] / n, "32nd": classes["32nd"] / n,
        "finer": classes["finer"] / n,
        "pos_ent": pos_ent, "mask_ent": mask_ent, "gap8": gap8, "gap_mode": gap_mode,
        "rep1": rep(1), "rep2": rep(2), "rep4": rep(4),
        "near1": near(1), "near4": near(4),
    }


KEYS = ("rows_per_bar", "notes_per_row", "jack_frac", "beat", "8th", "16th", "triplet",
        "24th", "32nd", "finer", "pos_ent", "mask_ent", "gap8", "gap_mode", "rep1", "rep2", "rep4",
        "near1", "near4", "hold_frac", "max_hold")


def aggregate(rows: list[dict]) -> dict:
    out = {"notes": sum(r["notes"] for r in rows), "n": len(rows)}
    for key in KEYS:
        out[key] = float(np.mean([r[key] for r in rows])) if rows else 0.0
    return out


def summarize(m: dict) -> str:
    return ("n %5d  rows/bar %5.2f  notes/row %4.2f  jack %5.3f  |  beat %.2f 8th %.2f 16th %.2f "
            "tri %.2f 24th %.2f 32nd %.2f finer %.2f  |  pos_ent %.3f mask_ent %.3f  gap8 %.2f  "
            "rep1 %.2f rep4 %.2f near1 %.2f near4 %.2f" % (
                m["notes"], m["rows_per_bar"], m["notes_per_row"], m["jack_frac"],
                m["beat"], m["8th"], m["16th"], m["triplet"], m["24th"], m["32nd"], m["finer"],
                m["pos_ent"], m["mask_ent"], m["gap8"], m["rep1"], m["rep4"], m["near1"], m["near4"]))


def metrics_for(path: str | Path, mel: np.ndarray | None = None) -> dict | None:
    from density_report import load_chart
    beatmap = load_chart(path)
    schedule = TimingSchedule.from_beatmap(beatmap)
    return style_metrics(beatmap, schedule, mel)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--samples-per-bin", type=int, default=60)
    parser.add_argument("--chart", nargs="*", default=None)
    parser.add_argument("--corpus", action="store_true")
    parser.add_argument("--pair-root", default=None,
                        help="mapperator_full-style root: <song>/ours/*.osu and <song>/mapper/*.osz")
    parser.add_argument("--ours-name", default="dbg_ctrl.osu")
    parser.add_argument("--songs", nargs="*", default=None)
    args = parser.parse_args()

    if args.chart:
        for path in args.chart:
            m = metrics_for(path)
            if m:
                print("%-46s %s" % (Path(path).name[:46], summarize(m)))
        return 0

    if args.pair_root:
        root = Path(args.pair_root)
        songs = args.songs or sorted(p.name for p in root.iterdir() if p.is_dir())
        groups = {"human": [], "ours": [], "mapper": []}
        for song in songs:
            human = sorted((Path(args.data) / song).glob("*.osu"))
            ours = sorted((root / song / "ours").glob(args.ours_name)) if (root / song / "ours").is_dir() else []
            if not ours and (root / song / args.ours_name).exists():
                ours = [root / song / args.ours_name]
            mapper = sorted((root / song / "mapper").glob("*.osz")) if (root / song / "mapper").is_dir() else []
            row = []
            for name, paths in (("human", human), ("ours", ours), ("mapper", mapper)):
                if paths:
                    m = metrics_for(paths[0])
                    if m:
                        groups[name].append(m)
                        row.append("%s n=%d" % (name, m["notes"]))
                else:
                    row.append("%s MISSING" % name)
            print("%-22s %s" % (song, "  ".join(row)))
        print()
        for name, rows in groups.items():
            if rows:
                print("%-8s %s" % (name, summarize(aggregate(rows))))
        return 0

    if not args.corpus:
        parser.error("pass --chart, --pair-root or --corpus")

    by_bin: list[list[dict]] = [[] for _ in BINS]
    charts = [c for c in find_charts(Path(args.data)) if c[1].stat().st_size > 0]
    stride = max(1, len(charts) // (args.samples_per_bin * len(BINS)))
    for folder, osu_path, _ in charts[::stride]:
        difficulty = read_difficulty(folder)
        index = next((i for i, (lo, hi) in enumerate(BINS) if lo <= difficulty < hi), None)
        if index is None or len(by_bin[index]) >= args.samples_per_bin:
            continue
        try:
            m = metrics_for(osu_path)
        except Exception:  # noqa: BLE001 - diagnostics only
            continue
        if m:
            by_bin[index].append(m)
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

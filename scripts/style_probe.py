"""Style probe for the two v2 sampling complaints (hand-pair alternation; density collapse).

Complaint 1: the model over-uses the "12 chord - 34 chord - 12 chord ..." figure, i.e. consecutive
two-note chords alternating between the left pair {0,1} and the right pair {2,3}. Build-up use is
fine; abuse is repetitive. Metric: the share of rows that are exactly a left/right pair chord, and
the length of maximal alternating runs.

Complaint 2: in places where the music is steady the chart suddenly thins out into an easier
pattern. The --window mode prints, per N-bar block, the row count, the pair-chord share and the
relative audio energy, so a density drop can be read against the music it sits on.

Usage:
  python scripts/style_probe.py --corpus
  python scripts/style_probe.py --chart path/to/a.osu
  python scripts/style_probe.py --song 1412241_2911240 --chart 'data/vc4k/cmp45/formal5-*.osu'
"""
from __future__ import annotations

import argparse
import glob

import numpy as np


def load_rows(path):
    """Per-row column sets (a row = all objects sharing one timestamp)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from vc4k.osu import load

    beatmap = load(path)
    by_time = {}
    for obj in beatmap.hit_objects:
        by_time.setdefault(round(obj.time, 3), set()).add(beatmap.column_of(obj))
    return [by_time[t] for t in sorted(by_time)]


def classify(columns):
    if columns == {0, 1}:
        return "L"
    if columns == {2, 3}:
        return "R"
    return "."


def alternating_runs(classes):
    runs, current, previous = [], 0, None
    for token in classes:
        if token in "LR" and token != previous:
            current += 1
            previous = token
        elif token in "LR":
            if current:
                runs.append(current)
            current, previous = 1, token
        else:
            if current:
                runs.append(current)
            current, previous = 0, None
    if current:
        runs.append(current)
    return runs


def pair_metrics(path):
    rows = load_rows(path)
    classes = [classify(columns) for columns in rows]
    runs = alternating_runs(classes)
    return {
        "rows": len(rows),
        "pair": sum(1 for c in classes if c in "LR") / max(len(rows), 1),
        "n4": sum(1 for r in runs if r >= 4),
        "n8": sum(1 for r in runs if r >= 8),
        "max": max(runs) if runs else 0,
    }


def report_corpus(glob_pattern):
    files = sorted(glob.glob(glob_pattern))
    metrics = []
    for path in files:
        try:
            row = pair_metrics(path)
        except Exception:
            continue
        if row["rows"] >= 50:
            metrics.append(row)
    if not metrics:
        print("no charts under", glob_pattern)
        return
    pair = np.array([m["pair"] for m in metrics])
    n8 = np.array([m["n8"] for m in metrics])
    mx = np.array([m["max"] for m in metrics])
    print("human corpus charts {}  rows/chart median {}".format(
        len(metrics), int(np.median([m["rows"] for m in metrics]))))
    for name, values in (("pair-chord share", pair), ("runs>=8/chart", n8), ("max alt-run", mx)):
        print("  {:18s} mean {:6.3f}  median {:6.3f}  p90 {:6.3f}  p99 {:6.3f}".format(
            name, values.mean(), np.median(values), np.percentile(values, 90),
            np.percentile(values, 99)))


def window_report(song, chart_patterns, data, cache, window):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from vc4k.dataset import bar_slot_spans, tokens_by_bar
    from vc4k.osu import load
    from vc4k.timing import TimingSchedule
    from vc4k.tokenizer import encode_tokens, first_bar_of

    human = sorted(glob.glob("{}/{}/*.osu".format(data, song)))[0]
    mel = np.load("{}/{}.npy".format(cache, song))
    beatmap = load(human)
    schedule = TimingSchedule.from_beatmap(beatmap)
    first = first_bar_of(beatmap, schedule)
    by_bar = tokens_by_bar(encode_tokens(beatmap, schedule), first)
    audio_last = schedule.bar_and_beat((len(mel) - 1) / 48)[0]
    last = max(max(by_bar) if by_bar else first, audio_last)
    spans = bar_slot_spans(schedule, first, last)
    energy, offset = [], 0
    for slots in spans:
        piece = mel[offset:offset + slots]
        energy.append(float(np.mean(10 ** (piece / 10))) if piece.size else 0.0)
        offset += slots
    energy = np.array(energy)

    charts = [human]
    for pattern in chart_patterns:
        charts.extend(sorted(glob.glob(pattern)))
    for path in charts:
        rows = load_rows(path)
        detail = []
        for columns in rows:
            row_time = None
        # Re-read with timestamps so rows can be placed in bars.
        from vc4k.osu import load as load_osu
        beatmap = load_osu(path)
        by_time = {}
        for obj in beatmap.hit_objects:
            by_time.setdefault(round(obj.time, 3), set()).add(beatmap.column_of(obj))
        for stamp in sorted(by_time):
            columns = by_time[stamp]
            bar, _ = schedule.bar_and_beat(schedule.beat_at(stamp))
            detail.append((bar - first, classify(columns)))
        print("\n== {}  rows {}".format(Path(path).name, len(detail)))
        print("   bar  rows  pair%  energy")
        for start in range(0, len(energy), window):
            block = [c for idx, c in detail if start <= idx < start + window]
            count = len(block)
            pair = sum(1 for c in block if c in "LR") / max(count, 1)
            print("   {:3d}  {:4d}  {:5.2f}  {:6.2f}".format(
                start, count, pair, 100.0 * energy[start:start + window].mean() /
                max(float(np.mean(energy)), 1e-9)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", action="store_true")
    parser.add_argument("--chart", nargs="*", default=None)
    parser.add_argument("--song", default=None, help="with --chart, also print the per-window table")
    parser.add_argument("--data", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--window", type=int, default=8)
    args = parser.parse_args()

    if args.corpus:
        report_corpus("{}/**/*.osu".format(args.data))
    if args.chart:
        if args.song:
            window_report(args.song, args.chart, args.data, args.cache, args.window)
        else:
            print("{:26s} {:>5s} {:>6s} {:>8s} {:>8s} {:>5s}".format(
                "chart", "rows", "pair", "runs>=4", "runs>=8", "max"))
            for pattern in args.chart:
                for path in sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]:
                    m = pair_metrics(path)
                    print("{:26s} {:5d} {:6.3f} {:8d} {:8d} {:5d}".format(
                        path.rsplit("/", 1)[-1][:26], m["rows"], m["pair"], m["n4"], m["n8"],
                        m["max"]))


if __name__ == "__main__":
    main()

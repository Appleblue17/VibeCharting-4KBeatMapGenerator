"""Per-window density agreement between two charts (the v4a gate 2 measurement).

For every 8-bar window, count note rows per bar in the human chart and in the generated chart,
then correlate the two sequences song by song. This is the sequence-level check that the plan
profile actually reaches the output, which the whole-song star rating cannot show.

    PYTHONPATH=src ~/mapperatorinator/.venv/bin/python scripts/hpc/window_density.py \
        --ours-root ~/vc4k_test/v4a --ours-name v4a.osu
"""
import argparse
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v3_compare import REPO, SONGS
from vc4k.osu import load
from vc4k.timing import TimingSchedule

WINDOW = 8


def window_rows(path, schedule):
    rows = {}
    for obj in load(path).hit_objects:
        rows.setdefault(round(obj.time, 3), 0)
    if not rows:
        return {}
    bars = [schedule.bar_and_beat(schedule.beat_at(t))[0] for t in sorted(rows)]
    first, last = min(bars), max(bars)
    counts = {}
    for bar in bars:
        counts[bar] = counts.get(bar, 0) + 1
    out = {}
    for start in range(first - first % WINDOW, last + 1, WINDOW):
        present = [b for b in range(start, start + WINDOW) if first <= b <= last]
        if present:
            out[start] = sum(counts.get(b, 0) for b in present) / len(present)
    return out


def pearson(xs, ys):
    if len(xs) < 3:
        return float("nan")
    mx, my = st.mean(xs), st.mean(ys)
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours-root", required=True)
    parser.add_argument("--ours-name", default="v4a.osu")
    parser.add_argument("--songs", default="")
    args = parser.parse_args()
    songs = args.songs.split() if args.songs else SONGS
    correlations, rows = [], []
    for song in songs:
        folder = REPO / "data/vc4k/samples" / song
        human = sorted(folder.glob("*.osu"))
        ours = Path(args.ours_root).expanduser() / song / args.ours_name
        if not human or not ours.exists():
            continue
        schedule = TimingSchedule.from_beatmap(load(human[0]))
        a = window_rows(human[0], schedule)
        b = window_rows(ours, schedule)
        common = sorted(set(a) & set(b))
        if len(common) < 3:
            continue
        xs = [a[k] for k in common]
        ys = [b[k] for k in common]
        r = pearson(xs, ys)
        correlations.append(r)
        rows.append((song, r, len(common),
                     st.mean(abs(x - y) for x, y in zip(xs, ys))))
    valid = [r for r in correlations if r == r]
    print("songs", len(rows), "windows/song mean %.1f" % st.mean([r[2] for r in rows]))
    print("per-song r: mean %+.3f  median %+.3f  min %+.3f  max %+.3f  r>=0.5: %d/%d"
          % (st.mean(valid), st.median(valid), min(valid), max(valid),
             sum(1 for r in valid if r >= 0.5), len(valid)))
    print("mean |rows/bar error| per window %.3f" % st.mean([r[3] for r in rows]))
    for song, r, count, error in sorted(rows, key=lambda r: r[1])[:6]:
        print("  %-18s r %+.3f  windows %2d  |err| %.2f" % (song, r, count, error))


if __name__ == "__main__":
    main()

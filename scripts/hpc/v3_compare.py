"""Compare v3 against ft1500 and the human reference on the fixed 30-song evaluation set.

All three charts come from the same songs and the same timing, so the only variable is the
charting model. Star rating uses rosu_pp (the same library as scripts/hpc/star_rating.py).
"""
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "vc4k/repo/src"))
from rosu_pp_py import Beatmap, Difficulty
from vc4k.osu import load
from vc4k.timing import TimingSchedule

SONGS = """1072867_2245375 1128596_2422800 1307846_2711344 1347618_2790753 1359424_3618014
1386965_2864883 1429714_3086631 1557840_3182325 1602476_3272578 1638216_3344055
1677199_4399292 1736080_3548186 1921040_3973406 1925249_4138088 1961221_4064579
1984411_4121559 2019520_5130443 2021201_4209296 2163301_4562249 2170099_4579796
2347454_5109529 272785_640821 415886_901049 424743_952615 434405_937378
587439_1243935 598277_1266266 642016_1361219 829383_1921554 928232_1938851""".split()

REPO = Path.home() / "vc4k/repo"
V3 = Path.home() / "vc4k_test/v3"
FT = Path.home() / "vc4k_test/mapperator_ft1500"


def stars(path):
    return float(Difficulty().calculate(Beatmap(path=str(path))).stars)


def rows_of(beatmap):
    rows = {}
    for obj in beatmap.hit_objects:
        rows.setdefault(round(obj.time, 3), set()).add(beatmap.column_of(obj))
    return rows


def longest_hand(beatmap, schedule, columns):
    rows = rows_of(beatmap)
    best, current = 0.0, None
    for time in sorted(rows):
        cells = rows[time]
        if cells and cells <= columns:
            current = [time, time] if current is None else [current[0], time]
        else:
            if current:
                best = max(best, schedule.beat_at(current[1]) - schedule.beat_at(current[0]))
            current = None
    if current:
        best = max(best, schedule.beat_at(current[1]) - schedule.beat_at(current[0]))
    return best


def longest_identical_rows(rows, times):
    """Longest run of consecutive rows with the same column set (the repetition-loop metric)."""
    best = run = 1
    previous = None
    for time in times:
        key = tuple(sorted(rows[time]))
        run = run + 1 if key == previous else 1
        previous = key
        best = max(best, run)
    return best


def repeat_fraction(rows, times, schedule, threshold):
    """Share of close consecutive row pairs that share a column (the jack texture)."""
    beats = [schedule.beat_at(t) for t in times]
    total = hits = 0
    for index in range(1, len(times)):
        gap = beats[index] - beats[index - 1]
        if 0 < gap <= threshold:
            total += 1
            hits += 1 if rows[times[index]] & rows[times[index - 1]] else 0
    return hits / max(total, 1)


def metrics(path):
    beatmap = load(path)
    schedule = TimingSchedule.from_beatmap(beatmap)
    rows = rows_of(beatmap)
    times = sorted(rows)
    beats = [schedule.beat_at(t) for t in times]
    bars = [int(beat // 4) for beat in beats]
    n_bars = max(bars) - min(bars) + 1 if bars else 1
    cells = sum(len(rows[t]) for t in times)
    per_column = {column: [] for column in range(4)}
    for time in times:
        for column in rows[time]:
            per_column[column].append(schedule.beat_at(time))
    jack = 0
    for column in range(4):
        own = sorted(per_column[column])
        jack += sum(1 for a, b in zip(own, own[1:]) if b - a <= 0.25)
    holds = sum(
        1 for obj in beatmap.hit_objects
        if obj.is_hold and obj.end_time and obj.end_time > obj.time)
    density = [
        sum(len(rows[t]) for t, bar in zip(times, bars) if start <= bar < start + 8) / 8.0
        for start in range(min(bars), max(bars) + 1, 8)
    ]
    return {
        "notes": len(beatmap.hit_objects),
        "rows": len(times),
        "rows_per_bar": len(times) / n_bars,
        "cells_per_row": cells / len(times),
        "jack": jack / cells,
        "hold": holds / len(beatmap.hit_objects),
        "density_sd": st.pstdev(density) if len(density) > 1 else 0.0,
        "one_hand": max(longest_hand(beatmap, schedule, {2, 3}),
                        longest_hand(beatmap, schedule, {0, 1})),
        "run_l": longest_hand(beatmap, schedule, {0, 1}),
        "run_r": longest_hand(beatmap, schedule, {2, 3}),
        "lonly": sum(1 for c in rows.values() if c and c <= {0, 1}) / len(times),
        "ronly": sum(1 for c in rows.values() if c and c <= {2, 3}) / len(times),
        "single": sum(1 for c in rows.values() if len(c) == 1) / len(times),
        "three": sum(1 for c in rows.values() if len(c) >= 3) / len(times),
        "rep25": repeat_fraction(rows, times, schedule, 0.25),
        "rep50": repeat_fraction(rows, times, schedule, 0.5),
        "ident_run": longest_identical_rows(rows, times),
        "stars": stars(path),
    }


def main():
    records = []
    for song in SONGS:
        folder = REPO / "data/vc4k/samples" / song
        human = sorted(folder.glob("*.osu"))
        ours = V3 / song / "v3.osu"
        base = FT / song / "ours" / "ft1500.osu"
        if not human or not ours.exists() or not base.exists():
            print("skip", song, bool(human), ours.exists(), base.exists())
            continue
        target = float(json.load(open(folder / "meta.json"))["difficultyrating"])
        records.append({
            "song": song, "target": target,
            "human": metrics(human[0]), "ft": metrics(base), "v3": metrics(ours),
        })

    print("n", len(records))
    keys = ["notes", "rows_per_bar", "cells_per_row", "jack", "hold", "density_sd",
            "one_hand", "run_l", "run_r", "lonly", "ronly", "single", "three",
            "rep25", "rep50", "ident_run", "stars"]
    print("%-18s %6s | %-32s | %-32s | %-32s" % ("metric", "target", "human", "ft1500", "v3"))
    for key in keys:
        def fmt(group):
            values = [r[group][key] for r in records]
            return "%7.3f (sd %5.3f)" % (st.mean(values), st.pstdev(values))
        if key == "stars":
            human = [r["human"]["stars"] for r in records]
            ft = [r["ft"]["stars"] for r in records]
            v3 = [r["v3"]["stars"] for r in records]
            print("%-18s %6.2f | %7.2f | err %+5.2f abs %4.2f | err %+5.2f abs %4.2f" % (
                "stars", st.mean([r["target"] for r in records]),
                st.mean(human), st.mean(ft) - st.mean(human),
                st.mean([abs(a - b) for a, b in zip(ft, [r["target"] for r in records])]),
                st.mean(v3) - st.mean(human),
                st.mean([abs(a - b) for a, b in zip(v3, [r["target"] for r in records])]),
            ))
        else:
            print("%-18s %6s | %-32s | %-32s | %-32s" % (
                key, "", fmt("human"), fmt("ft"), fmt("v3")))

    for key in ("one_hand", "density_sd", "ident_run"):
        values = [r["v3"][key] for r in records]
        print("v3 %s max %.2f  >8: %d" % (key, max(values), sum(1 for v in values if v > 8)))
    for key in ("one_hand", "density_sd"):
        values = [r["ft"][key] for r in records]
        print("ft1500 %s max %.2f  >8: %d" % (key, max(values), sum(1 for v in values if v > 8)))

    def lin(xs, ys):
        mx, my = st.mean(xs), st.mean(ys)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        return cov / (vx * vy) ** 0.5, cov / vx

    for label in ("human", "ft", "v3"):
        xs = [r["target"] for r in records]
        ys = [r[label]["stars"] for r in records]
        corr, slope = lin(xs, ys)
        print("%-6s corr %.3f slope %.2f  |err|>1: %2d  >2: %2d" % (
            label, corr, slope,
            sum(1 for a, b in zip(xs, ys) if abs(a - b) > 1),
            sum(1 for a, b in zip(xs, ys) if abs(a - b) > 2)))
    print()
    print("%-18s %5s %6s %6s %6s | %8s %8s | %6s %6s | %6s %6s" % (
        "song", "d", "d_ft", "d_v3", "d_h", "oh_ft", "oh_v3", "densft", "densv3",
        "jp_ft", "jp_v3"))
    for r in sorted(records, key=lambda r: -abs(r["v3"]["stars"] - r["target"])):
        print("%-18s %5.2f %6.2f %6.2f %6.2f | %8.1f %8.1f | %6.2f %6.2f | %5.2f %5.2f" % (
            r["song"], r["target"], r["ft"]["stars"], r["v3"]["stars"], r["human"]["stars"],
            r["ft"]["one_hand"], r["v3"]["one_hand"],
            r["ft"]["density_sd"], r["v3"]["density_sd"],
            r["ft"]["jack"], r["v3"]["jack"]))


if __name__ == "__main__":
    main()

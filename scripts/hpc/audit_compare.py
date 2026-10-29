"""Compare a new arm against the human chart and the previous model on the 30-song set.

Reuses the metric implementation from v3_compare.py (star rating via rosu_pp, rows/cells, one-hand
runs, repetition), then adds the pattern-level top-k n-gram count/coverage from
`src/vc4k/repetition.py`. The only variable between arms is the chart, so the same timing and
difficulty target apply. Pattern warnings require both a high count and coverage; count alone does
not distinguish a loop from a single 16-row block in a short chart.

    PYTHONPATH=src ~/mapperatorinator/.venv/bin/python scripts/hpc/audit_compare.py \
        --ours-root ~/vc4k_test/v4a --ours-name v4a.osu \
        --base-root ~/vc4k_test/v3 --base-name v3.osu
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from v3_compare import REPO, SONGS, metrics
from vc4k.repetition import chart_loop_repeats, chart_repeat_stats


def linear(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    variance = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / variance if variance else 0.0
    corr = slope * (st.pstdev(xs) / st.pstdev(ys)) if st.pstdev(ys) else 0.0
    return corr, slope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours-root", required=True)
    parser.add_argument("--ours-name", default="v4a.osu")
    parser.add_argument("--base-root", default="")
    parser.add_argument("--base-name", default="v3.osu")
    parser.add_argument("--songs", default="")
    parser.add_argument("--repeat-k", type=int, default=16,
                        help="row-window length for the pattern-level repetition audit")
    parser.add_argument("--repeat-min-count", type=int, default=20,
                        help="top-ngram count required for a repetition warning")
    parser.add_argument("--repeat-min-coverage", type=float, default=0.05,
                        help="repeat coverage required for an n-gram repetition warning")
    parser.add_argument("--repeat-max-period", type=int, default=32,
                        help="largest tandem period to scan")
    parser.add_argument("--repeat-min-span", type=int, default=16,
                        help="minimum rows covered by a tandem repeat")
    parser.add_argument("--repeat-min-repeats", type=float, default=3.0,
                        help="minimum periods in a tandem repeat before the tiered rule applies")
    parser.add_argument("--repeat-delta", type=float, default=0.02,
                        help="tandem coverage excess over the same-song human repeat for a "
                             "relative warning")
    parser.add_argument("--ident-run-limit", type=int, default=8,
                        help="flag a chart whose longest run of identical chords reaches this")
    args = parser.parse_args()
    tandem_kwargs = dict(
        max_period=args.repeat_max_period,
        min_span=args.repeat_min_span,
        min_repeats=args.repeat_min_repeats,
    )

    songs = args.songs.split() if args.songs else SONGS
    records = []
    for song in songs:
        folder = REPO / "data/vc4k/samples" / song
        human = sorted(folder.glob("*.osu"))
        ours = Path(args.ours_root).expanduser() / song / args.ours_name
        if not human or not ours.exists():
            print("skip", song, bool(human), ours.exists())
            continue
        base = None
        if args.base_root:
            candidate = Path(args.base_root).expanduser() / song / args.base_name
            base = candidate if candidate.exists() else None
        target = float(json.load(open(folder / "meta.json"))["difficultyrating"])
        record = {"song": song, "target": target, "human": metrics(human[0]),
                  "ours": metrics(ours)}
        record["human_repeat"] = chart_repeat_stats(
            human[0], args.repeat_k, min_count=args.repeat_min_count)
        record["ours_repeat"] = chart_repeat_stats(
            ours, args.repeat_k, min_count=args.repeat_min_count)
        record["human_loops"] = chart_loop_repeats(human[0], **tandem_kwargs)
        record["ours_loops"] = chart_loop_repeats(ours, **tandem_kwargs)
        if base is not None:
            record["base"] = metrics(base)
            record["base_repeat"] = chart_repeat_stats(
                base, args.repeat_k, min_count=args.repeat_min_count)
            record["base_loops"] = chart_loop_repeats(base, **tandem_kwargs)
        records.append(record)

    if not records:
        raise SystemExit("no charts matched")

    def mean(group, key):
        return st.mean([r[group][key] for r in records if group in r])

    print("songs", len(records), "ours", args.ours_name,
          "base", args.base_name if args.base_root else "-")
    print("%-18s %6s | %-24s | %-24s | %-24s" % (
        "metric", "target", "human", "base", "ours"))
    keys = ["notes", "rows_per_bar", "cells_per_row", "jack", "hold", "density_sd",
            "one_hand", "rep25", "rep50", "ident_run", "stars"]

    def fmt(group, key):
        values = [r[group][key] for r in records if group in r]
        return "%7.3f (sd %5.3f)" % (st.mean(values), st.pstdev(values))

    for key in keys:
        if key == "stars":
            continue
        print("%-18s %6s | %-24s | %-24s | %-24s" % (
            key, "", fmt("human", key),
            fmt("base", key) if args.base_root else "-", fmt("ours", key)))

    targets = [r["target"] for r in records]
    for label in (["base", "ours"] if args.base_root else ["ours"]):
        stars = [r[label]["stars"] for r in records]
        signed = st.mean(s - t for s, t in zip(stars, targets))
        absolute = st.mean(abs(s - t) for s, t in zip(stars, targets))
        corr, slope = linear(targets, stars)
        print("%-18s signed %+5.2f  abs %5.2f  corr %5.2f  slope %5.2f  |err|>1 %2d  >2 %2d"
              % (label, signed, absolute, corr, slope,
                 sum(1 for s, t in zip(stars, targets) if abs(s - t) > 1),
                 sum(1 for s, t in zip(stars, targets) if abs(s - t) > 2)))
    for label in (["base", "ours"] if args.base_root else ["ours"]):
        print("%-6s one_hand max %5.1f (>8: %2d)  ident_run max %3d  density_sd max %5.2f"
              % (label,
                 max(r[label]["one_hand"] for r in records),
                 sum(1 for r in records if r[label]["one_hand"] > 8),
                 max(r[label]["ident_run"] for r in records),
                 max(r[label]["density_sd"] for r in records)))

    print()
    # Pattern table: count warnings, mean coverage, mean covered rows.
    print("%-18s %8s %10s %10s %10s" % (
        "pattern", "flagged", "mean cov", "max cov", "mean rows"))
    for label in ("human", "base", "ours"):
        if label == "base" and not args.base_root:
            continue
        entries = [r.get(label + "_repeat") for r in records]
        entries = [s for s in entries if s is not None]
        if not entries:
            continue
        flagged = sum(1 for s in entries
                      if s.count >= args.repeat_min_count
                      and s.coverage >= args.repeat_min_coverage)
        print("%-18s %8s %9.1f%% %9.1f%% %10.0f" % (
            "repeat-" + label, "{}/{}".format(flagged, len(entries)),
            100.0 * st.mean(s.coverage for s in entries),
            100.0 * max(s.coverage for s in entries),
            st.mean(s.covered_rows for s in entries)))
    for label in ("base", "ours"):
        if label == "base" and not args.base_root:
            continue
        flagged = [r["song"] for r in records
                   if r.get(label + "_repeat") is not None
                   and r[label + "_repeat"].count >= args.repeat_min_count
                   and r[label + "_repeat"].coverage >= args.repeat_min_coverage]
        print("{} repetition warnings: {}/{} {}".format(
            label, len(flagged), len(records), " ".join(flagged)))
    print()
    # Tandem (any-period) table.  Flagged means at least one candidate passes the tiered rule.
    print("%-18s %8s %10s %10s %8s %8s" % (
        "tandem", "flagged", "mean cov", "max cov", "mean p", "mean reps"))
    for label in ("human", "base", "ours"):
        if label == "base" and not args.base_root:
            continue
        entries = [r.get(label + "_loops") or [] for r in records]
        best = [candidate[0] for candidate in entries if candidate]
        flagged = sum(1 for candidate in entries if candidate)
        if not best:
            print("%-18s %8s" % ("tandem-" + label, "{}/{}".format(flagged, len(entries))))
            continue
        print("%-18s %8s %9.1f%% %9.1f%% %8.1f %8.1f" % (
            "tandem-" + label, "{}/{}".format(flagged, len(entries)),
            100.0 * st.mean(c.coverage for c in best),
            100.0 * max(c.coverage for c in best),
            st.mean(c.period for c in best),
            st.mean(c.repeats for c in best),
        ))
    for label in ("base", "ours"):
        if label == "base" and not args.base_root:
            continue
        relative = []
        for r in records:
            ours = r.get(label + "_loops") or []
            human = r.get("human_loops") or []
            if not ours:
                continue
            ours_cov = max(c.coverage for c in ours)
            human_cov = max((c.coverage for c in human), default=0.0)
            if ours_cov >= human_cov + args.repeat_delta:
                relative.append((r["song"], ours[0], human_cov))
        print("{} tandem absolute {}/{}; relative {}/{} {}".format(
            label,
            sum(1 for r in records if r.get(label + "_loops")),
            len(records),
            len(relative), len(records),
            " ".join(song for song, _, _ in relative),
        ))
        for song, best, human_cov in relative[:8]:
            print("  %-18s ours p=%d span=%d reps=%.1f cov=%.1f%% human cov=%.1f%%" % (
                song, best.period, best.span, best.repeats, 100 * best.coverage,
                100 * human_cov))
    for label in ("human", "base", "ours"):
        if label == "base" and not args.base_root:
            continue
        flagged = [(r["song"], r[label]["ident_run"]) for r in records
                   if r[label]["ident_run"] >= args.ident_run_limit]
        print("{} ident_run>={}: {}/{} {}".format(
            label, args.ident_run_limit, len(flagged), len(records),
            " ".join("{}={}".format(song, value) for song, value in flagged)))
    print()
    print("%-18s %5s %7s %7s %7s | %6s %6s | %5s %5s" % (
        "song", "d", "d_h", "d_base", "d_ours", "ir_b", "ir_o", "jp_b", "jp_o"))
    for r in sorted(records, key=lambda r: -abs(r["ours"]["stars"] - r["target"])):
        base = r.get("base", {})
        print("%-18s %5.2f %7.2f %7s %7.2f | %6s %6d | %5s %5.2f" % (
            r["song"], r["target"], r["human"]["stars"],
            "%.2f" % base["stars"] if base else "-", r["ours"]["stars"],
            "%d" % base["ident_run"] if base else "-", r["ours"]["ident_run"],
            "%.2f" % base["jack"] if base else "-", r["ours"]["jack"]))


if __name__ == "__main__":
    main()

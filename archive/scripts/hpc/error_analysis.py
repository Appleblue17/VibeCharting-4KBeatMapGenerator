"""What drives the residual star error? Decompose the 30-song audit by texture.

Prints the worst songs' full metric vectors (human / v3 / v4a) and the correlation of the v4a
star error with each texture delta across all 30 songs. The question it answers: when density
already matches the human chart, is the residual difficulty coming from jacks/holds/one-hand runs
or from the density/chord allocation itself?

    PYTHONPATH=src ~/mapperatorinator/.venv/bin/python scripts/hpc/error_analysis.py
"""
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v3_compare import REPO, SONGS, metrics

V3 = Path.home() / "vc4k_test/v3"
V4A = Path.home() / "vc4k_test/v4a"
KEYS = ("notes", "rows_per_bar", "cells_per_row", "jack", "hold", "density_sd",
        "one_hand", "rep25", "ident_run", "stars")


def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def main():
    records = []
    for song in SONGS:
        folder = REPO / "data/vc4k/samples" / song
        human_path = sorted(folder.glob("*.osu"))[0]
        v3_path = V3 / song / "v3.osu"
        v4a_path = V4A / song / "v4a.osu"
        if not v3_path.exists() or not v4a_path.exists():
            continue
        target = float(json.load(open(folder / "meta.json"))["difficultyrating"])
        records.append({
            "song": song, "target": target,
            "human": metrics(human_path), "v3": metrics(v3_path), "v4a": metrics(v4a_path),
        })

    print("=== biggest |err| songs ===")
    for r in sorted(records, key=lambda r: -abs(r["v4a"]["stars"] - r["target"]))[:5]:
        print("%-18s d %.2f  stars h/v3/v4a %.2f/%.2f/%.2f  err %+.2f"
              % (r["song"], r["target"], r["human"]["stars"], r["v3"]["stars"],
                 r["v4a"]["stars"], r["v4a"]["stars"] - r["target"]))
        for key in KEYS[:-1]:
            print("    %-14s h %6.3f  v3 %6.3f  v4a %6.3f"
                  % (key, r["human"][key], r["v3"][key], r["v4a"][key]))

    deltas = {
        "notes_ratio": lambda h, o: o["notes"] / max(h["notes"], 1),
        "rows/bar diff": lambda h, o: o["rows_per_bar"] - h["rows_per_bar"],
        "cells/row diff": lambda h, o: o["cells_per_row"] - h["cells_per_row"],
        "jack diff": lambda h, o: o["jack"] - h["jack"],
        "hold diff": lambda h, o: o["hold"] - h["hold"],
        "density_sd diff": lambda h, o: o["density_sd"] - h["density_sd"],
        "one_hand diff": lambda h, o: o["one_hand"] - h["one_hand"],
        "rep25 diff": lambda h, o: o["rep25"] - h["rep25"],
        "ident_run diff": lambda h, o: o["ident_run"] - h["ident_run"],
    }
    err = [r["v4a"]["stars"] - r["target"] for r in records]
    print()
    print("=== correlation of v4a star error with texture deltas (n=%d) ===" % len(records))
    for name, fn in deltas.items():
        values = [fn(r["human"], r["v4a"]) for r in records]
        print("  %-16s r %+0.3f" % (name, pearson(values, err)))
    # The two outlier songs, and what their density/chord allocation looks like.
    print()
    for r in sorted(records, key=lambda r: -abs(r["v4a"]["stars"] - r["target"]))[:2]:
        h, o = r["human"], r["v4a"]
        print("%s: notes %d vs %d (%.2fx), rows/bar %.2f vs %.2f, cells/row %.2f vs %.2f, "
              "jack %.2f vs %.2f, one-hand %.1f vs %.1f"
              % (r["song"], h["notes"], o["notes"], o["notes"] / max(h["notes"], 1),
                 h["rows_per_bar"], o["rows_per_bar"], h["cells_per_row"], o["cells_per_row"],
                 h["jack"], o["jack"], h["one_hand"], o["one_hand"]))


if __name__ == "__main__":
    main()

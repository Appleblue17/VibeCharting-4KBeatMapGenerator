#!/usr/bin/env python3
"""Select a deterministic census cohort and split it into Slurm-array parts.

The profile file has one record per usable chart.  We exclude the fixed 30-song evaluation set and
(optionally) songs already in a hard pool, then require both the .osu sample and the mel cache to
exist.  The output is one song per line; each part file can be passed to gen_prefix.py as --songs.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

EVAL_SETS = (
    "1072867,1128596,1307846,1347618,1359424,1386965,1429714,1557840,1602476,1638216,"
    "1677199,1736080,1921040,1925249,1961221,1984411,2019520,2021201,2163301,2170099,"
    "2347454,272785,415886,424743,434405,587439,598277,642016,829383,928232"
)


def pool_songs(path: str | None) -> set[str]:
    if not path:
        return set()
    root = Path(path)
    summary = root / "summary.json" if root.is_dir() else root
    if not summary.exists():
        raise SystemExit("pool summary not found: " + str(summary))
    return {row["song"] for row in json.load(open(summary))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="data/vc4k/profile/human_2000.jsonl")
    parser.add_argument("--samples", default="data/vc4k/samples")
    parser.add_argument("--mel", default="data/vc4k/mel")
    parser.add_argument("--count", type=int, default=250)
    parser.add_argument("--parts", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude-sets", default=EVAL_SETS)
    parser.add_argument("--exclude-pool", default=None,
                        help="a hard-pool directory or summary.json whose songs should be skipped")
    parser.add_argument("--out", required=True, help="output prefix, e.g. ~/vc4k_test/census250")
    args = parser.parse_args()

    excluded = {s.strip() for s in args.exclude_sets.split(",") if s.strip()}
    excluded |= pool_songs(args.exclude_pool)
    samples = Path(args.samples)
    mel = Path(args.mel)
    seen: dict[str, dict] = {}
    for line in open(args.profile):
        rec = json.loads(line)
        name = rec["name"]
        if name.split("_")[0] in excluded or name in excluded or name in seen:
            continue
        if not (samples / name).is_dir():
            continue
        if not (mel / (name + ".npy")).exists():
            continue
        seen[name] = rec

    names = sorted(seen)
    if args.count < len(names):
        names = sorted(random.Random(args.seed).sample(names, args.count))
    parts = [names[index::args.parts] for index in range(args.parts)]

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name(out.name + "_songs.txt").write_text("\n".join(names) + "\n")
    for index, part in enumerate(parts):
        out.with_name(out.name + "_part{}.txt".format(index)).write_text("\n".join(part) + "\n")
    print("available", len(seen), "selected", len(names), "parts", args.parts)
    print("part sizes", [len(part) for part in parts])
    print("wrote", out.with_name(out.name + "_songs.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

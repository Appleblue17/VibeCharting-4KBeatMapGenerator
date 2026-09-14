#!/usr/bin/env python3
"""Fetch usable osu!mania 4K charts from the HF WebDataset into data/vc4k/samples.

Streams shard(s) over HTTP and stops as soon as --count usable charts are saved. A chart is
usable when it is mania 4K, parses, has >= --min-notes notes, and has no key+slot collisions.

Usage:
    python scripts/fetch_corpus.py --count 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vc4k.corpus import fetch_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--out", default="data/vc4k/samples")
    parser.add_argument("--shard-start", type=int, default=0)
    parser.add_argument("--max-shards", type=int, default=4)
    parser.add_argument("--min-notes", type=int, default=50)
    args = parser.parse_args()
    saved = fetch_corpus(
        args.out,
        count=args.count,
        shard_start=args.shard_start,
        max_shards=args.max_shards,
        min_notes=args.min_notes,
    )
    print("saved {} usable charts to {}".format(saved, args.out))
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())

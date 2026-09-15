#!/usr/bin/env python3
"""Fetch a handful of osu!mania 4K beatmaps (with audio) from the HF WebDataset.

This is a Stage 0 smoke-test helper only. It uses the standard library alone:
it range-fetches the *front* of one WebDataset shard and parses the tar stream
in memory, so the full dataset (tens of GB) is never downloaded.

The output mirrors the layout GOCT expects:

    data/goct_samples/<setid>_<beatmapid>/
        <AudioFilename from the .osu>   <- audio
        <beatmapid>.osu                 <- chart
        meta.json                       <- difficulty / metadata for conditioning

Usage:
    python3 scripts/goct/fetch_samples.py --count 10
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request

SHARD = (
    "https://huggingface.co/datasets/project-riz/osu-beatmaps/"
    "resolve/main/compressed/data-000000.tar"
)
AUDIO_RE = re.compile(r"\.(mp3|opus|ogg|wav)$")
MANIA_MODE = 3


def fetch_range(url: str, start: int, end: int) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


def iter_tar(buffer: bytes):
    """Yield (path, data) for each regular file in a tar buffer.

    Handles POSIX PAX extended headers ('x'), which WebDataset writes and which
    would otherwise hide the real filename.
    """
    offset = 0
    pax: dict[str, str] = {}
    while offset + 512 <= len(buffer):
        header = buffer[offset:offset + 512]
        if header == b"\0" * 512:
            return
        name = header[0:100].split(b"\0")[0].decode("utf-8", "replace")
        size_field = header[124:136].split(b"\0")[0].strip()
        try:
            size = int(size_field, 8) if size_field else 0
        except ValueError:
            size = 0
        typeflag = header[156:157]
        data_start = offset + 512
        data_end = data_start + size
        if typeflag in (b"x", b"g"):
            content = buffer[data_start:data_end].decode("utf-8", "replace")
            meta = {}
            for line in content.splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    meta[key] = value
            if typeflag == b"x":
                pax = meta
            offset = data_start + ((size + 511) // 512) * 512
            continue
        path = pax.get("path", name)
        pax = {}
        if data_end > len(buffer):
            return  # truncated: ask for a larger window
        yield path, buffer[data_start:data_end]
        offset = data_start + ((size + 511) // 512) * 512


def audio_filename(content: str) -> str:
    match = re.search(r"[Aa]udioFilename:\s*(.+)", content)
    return match.group(1).strip() if match else "audio.mp3"


def save_beatmap(beatmap: dict, audio: bytes, out_dir: str) -> bool:
    content = beatmap.get("content")
    if not content or "osu file format" not in content:
        return False
    if beatmap.get("mode") != MANIA_MODE:
        return False
    if int(beatmap.get("diff_size") or 0) != 4:
        return False

    set_id = beatmap.get("beatmapset_id")
    beatmap_id = beatmap.get("beatmap_id")
    folder = os.path.join(out_dir, f"{set_id}_{beatmap_id}")
    os.makedirs(folder, exist_ok=True)

    with open(os.path.join(folder, audio_filename(content)), "wb") as handle:
        handle.write(audio)
    with open(os.path.join(folder, f"{beatmap_id}.osu"), "w", encoding="utf-8") as handle:
        handle.write(content)

    keep = {k: beatmap.get(k) for k in (
        "beatmap_id", "beatmapset_id", "artist", "title", "version", "creator",
        "mode", "diff_size", "difficultyrating", "favourite_count", "playcount",
        "rating", "approved", "bpm",
    )}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(keep, handle, indent=2, ensure_ascii=False)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10, help="beatmaps to save")
    parser.add_argument("--out", default="data/goct_samples")
    parser.add_argument("--shard", default=SHARD)
    parser.add_argument("--mb", type=int, default=120, help="shard front to fetch (MB)")
    args = parser.parse_args()

    print(f"range-fetching first {args.mb} MB of {args.shard.rsplit('/', 1)[-1]}")
    window = fetch_range(args.shard, 0, args.mb * 1024 * 1024 - 1)
    print(f"got {len(window) / 1e6:.1f} MB")

    saved = 0
    pending: bytes | None = None
    for path, data in iter_tar(window):
        if path.endswith(".json"):
            pending = data
        elif AUDIO_RE.search(path) and pending is not None:
            try:
                meta = json.loads(pending)
            except json.JSONDecodeError:
                pending = None
                continue
            for beatmap in meta.get("beatmaps", []):
                if save_beatmap(beatmap, data, args.out):
                    saved += 1
                    print(f"  saved {saved}: {beatmap.get('artist')} - "
                          f"{beatmap.get('title')} [{beatmap.get('version')}] "
                          f"star={beatmap.get('difficultyrating')}")
                    if saved >= args.count:
                        print(f"done: {saved} beatmaps in {args.out}")
                        return 0
            pending = None

    print(f"only found {saved} mania 4K beatmaps in the window; "
          f"increase --mb if more are needed")
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())

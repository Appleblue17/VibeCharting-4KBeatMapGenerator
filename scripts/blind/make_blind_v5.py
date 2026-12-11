#!/usr/bin/env python3
"""Package human / Mapperatorinator / v5 charts as randomized A/B/C blind .osz files."""
from __future__ import annotations

import argparse
import json
import random
import re
import zipfile
from pathlib import Path


def field(text: str, key: str) -> str:
    match = re.search(r"(?m)^" + re.escape(key) + r":(.*)$", text)
    return match.group(1).strip() if match else ""


def sanitize(text: str, label: str, title: str, artist: str) -> str:
    text = re.sub(r"(?m)^Version:.*$", "Version:" + label, text)
    text = re.sub(r"(?m)^Creator:.*$", "Creator:-", text)
    text = re.sub(r"(?m)^Tags:.*$", "Tags:", text)
    text = re.sub(r"(?m)^(BeatmapID|BeatmapSetID):.*\n?", "", text)
    text = re.sub(r"(?m)^(TitleUnicode|ArtistUnicode):.*\n?", "", text)
    text = re.sub(r"(?m)^Title:.*$", "Title:" + title, text)
    text = re.sub(r"(?m)^Artist:.*$", "Artist:" + artist, text)
    text = re.sub(r"(?m)^AudioFilename:.*$", "AudioFilename:audio.mp3", text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", default="/root/blind_v5/inputs")
    parser.add_argument("--mapper", default="/root/blind_v5/mapper")
    parser.add_argument("--ours", default="/root/blind_v5/ours")
    parser.add_argument("--out", default="/root/blind_v5/packages")
    parser.add_argument("--salt", default="v5")
    args = parser.parse_args()

    inputs = Path(args.inputs)
    mapper_root = Path(args.mapper)
    ours_root = Path(args.ours)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mapping = {}
    for folder in sorted(p for p in inputs.iterdir() if p.is_dir()):
        song = folder.name
        human_files = sorted(folder.glob("*.osu"))
        mapper_files = sorted((mapper_root / song).glob("*.osu")) if (mapper_root / song).is_dir() else []
        ours = ours_root / song / "ours.osu"
        audio = folder / "audio.mp3"
        if not human_files or not mapper_files or not ours.exists() or not audio.exists():
            print("SKIP", song, len(human_files), len(mapper_files), ours.exists(), audio.exists())
            continue
        human_text = human_files[0].read_text(encoding="utf-8-sig")
        title = field(human_text, "Title")
        artist = field(human_text, "Artist")
        sources = {
            "human": human_files[0],
            "mapper": mapper_files[0],
            "ours": ours,
        }
        labels = ["A", "B", "C"]
        random.Random(song + "-" + args.salt).shuffle(labels)
        assignment = {key: labels[i] for i, key in enumerate(sources)}
        mapping[song] = assignment
        with zipfile.ZipFile(out / (song + ".osz"), "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(audio, arcname="audio.mp3")
            for key, path in sources.items():
                label = assignment[key]
                text = sanitize(path.read_text(encoding="utf-8-sig"), label, title, artist)
                archive.writestr(label + ".osu", text)
        print(song, assignment)

    (out / "blind_map.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print("wrote", out / "blind_map.json", "packages", len(mapping))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

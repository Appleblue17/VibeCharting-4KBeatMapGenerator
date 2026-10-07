"""Helpers for the local on-disk sample tree (one folder per chart).

data/vc4k/samples/<setid>_<bid>/ holds <bid>.osu, the audio, and meta.json. These helpers are shared
by the training and generation CLIs so chart discovery, difficulty lookup, and stem-stride parsing
live in one place instead of being copied into every script.
"""
from __future__ import annotations

import json
from pathlib import Path

AUDIO_EXT = (".mp3", ".ogg", ".opus", ".wav", ".flac")


def parse_stem_strides(value):
    """Parse a comma-separated stem-stride string; empty/None means the legacy two-conv stem."""
    if not value:
        return None
    return tuple(int(part) for part in str(value).split(",") if part.strip())


def find_audio(folder: Path) -> Path:
    """The first audio file next to a chart, or exit if the folder has none."""
    for candidate in sorted(folder.iterdir()):
        if candidate.suffix.lower() in AUDIO_EXT:
            return candidate
    raise SystemExit("no audio file next to the .osu")


def find_charts(root: Path):
    """(folder, .osu, audio) for every sample folder that has both, in sorted order."""
    charts = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        osu = sorted(folder.glob("*.osu"))
        audio = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in AUDIO_EXT]
        if osu and audio:
            charts.append((folder, osu[0], audio[0]))
    return charts


def set_key(folder: Path) -> str:
    """Beatmapset id; charts of one song share audio, so they must not straddle the split."""
    return folder.name.split("_", 1)[0]


def read_difficulty(folder: Path) -> float:
    """The chart's star rating from meta.json (0.0 when absent or unreadable)."""
    meta = folder / "meta.json"
    if meta.exists():
        try:
            return float(json.loads(meta.read_text()).get("difficultyrating") or 0.0)
        except (json.JSONDecodeError, ValueError):
            return 0.0
    return 0.0

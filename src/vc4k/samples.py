"""Helpers for the local on-disk sample tree (one folder per chart).

data/vc4k/samples/<setid>_<bid>/ holds <bid>.osu, the audio, and meta.json. These helpers are shared
by the training and generation CLIs so chart discovery, difficulty lookup, and stem-stride parsing
live in one place instead of being copied into every script.
"""
from __future__ import annotations

import json
import math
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


def find_charts(root: Path, *, require_audio: bool = True):
    """(folder, .osu, audio) for every sample folder that has both, in sorted order.

    ``require_audio=False`` keeps folders that only carry the chart and a cached mel, which is
    enough for teacher-forced training. The audio entry is then ``None``.
    """
    charts = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        osu = sorted(folder.glob("*.osu"))
        audio = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in AUDIO_EXT]
        if osu and (audio or not require_audio):
            charts.append((folder, osu[0], audio[0] if audio else None))
    return charts


def set_key(folder: Path) -> str:
    """Beatmapset id; charts of one song share audio, so they must not straddle the split."""
    return folder.name.split("_", 1)[0]


def read_meta(folder: Path) -> dict:
    """The chart's meta.json as a dict ({} when absent or unreadable)."""
    meta = folder / "meta.json"
    if meta.exists():
        try:
            payload = json.loads(meta.read_text())
        except (json.JSONDecodeError, ValueError):
            return {}
        return payload if isinstance(payload, dict) else {}
    return {}


def read_difficulty(folder: Path) -> float:
    """The chart's star rating from meta.json (0.0 when absent or unreadable)."""
    try:
        return float(read_meta(folder).get("difficultyrating") or 0.0)
    except (TypeError, ValueError):
        return 0.0


RANK_BY = ("popularity", "playcount", "favourite_count", "rating")


def popularity(meta: dict, rank_by: str = "popularity") -> float:
    """A chart's popularity score for top-N selection.

    ``popularity`` is the log-sum of downloads and likes, ``log1p(playcount) + log1p(
    favourite_count)``: the log keeps the two signals on a comparable scale, so neither the
    1.7M-play farm map nor the 5k-favourite niche map dominates the ranking on its own. The
    individual fields stay available so their effect can be measured separately.
    """
    def value(key: str) -> float:
        try:
            return max(0.0, float(meta.get(key) or 0.0))
        except (TypeError, ValueError):
            return 0.0

    if rank_by == "playcount":
        return value("playcount")
    if rank_by == "favourite_count":
        return value("favourite_count")
    if rank_by == "rating":
        return value("rating")
    if rank_by == "popularity":
        return math.log1p(value("playcount")) + math.log1p(value("favourite_count"))
    raise ValueError("unknown rank_by: {}".format(rank_by))


def select_charts(
    charts,
    *,
    min_difficulty: float | None = None,
    max_difficulty: float | None = None,
    top_n: int | None = None,
    rank_by: str = "popularity",
):
    """Filter ``(folder, .osu, audio)`` triples by difficulty and keep the N most popular.

    Difficulty is the dataset's star rating (``meta.json.difficultyrating``); charts below
    ``min_difficulty`` or above ``max_difficulty`` are dropped. ``top_n`` then keeps only the N
    charts with the highest :func:`popularity`, breaking ties by folder name so the choice is
    deterministic. ``top_n == 0`` means "no popularity filter" (TOML cannot express None). With
    every argument None the input list is returned unchanged.
    """
    if top_n == 0:
        top_n = None
    if min_difficulty is None and max_difficulty is None and top_n is None:
        return list(charts)
    scored = []
    for folder, osu_path, audio in charts:
        meta = read_meta(folder)
        try:
            difficulty = float(meta.get("difficultyrating") or 0.0)
        except (TypeError, ValueError):
            difficulty = 0.0
        if min_difficulty is not None and difficulty < min_difficulty:
            continue
        if max_difficulty is not None and difficulty > max_difficulty:
            continue
        scored.append((popularity(meta, rank_by), folder.name, folder, osu_path, audio))
    if top_n is not None:
        scored.sort(key=lambda item: (-item[0], item[1]))
        scored = scored[:top_n]
    return [(folder, osu_path, audio) for _, _, folder, osu_path, audio in scored]

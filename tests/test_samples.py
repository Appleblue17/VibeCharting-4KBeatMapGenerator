"""Tests for the shared local-sample helpers used by the training/generation CLIs."""
import json
import math
from pathlib import Path

import pytest

from vc4k.samples import (
    find_audio,
    find_charts,
    parse_stem_strides,
    popularity,
    read_difficulty,
    select_charts,
    set_key,
)


def make_sample(root: Path, name: str, difficulty: float = 5.5) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "a.mp3").write_bytes(b"x")
    (folder / "1.osu").write_text("osu file format v14\n", encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps({"difficultyrating": difficulty}), encoding="utf-8")
    return folder


def test_parse_stem_strides():
    assert parse_stem_strides("") is None
    assert parse_stem_strides(None) is None
    assert parse_stem_strides("1,2,2,2") == (1, 2, 2, 2)
    assert parse_stem_strides("4, 2, 2") == (4, 2, 2)


def test_read_difficulty(tmp_path):
    folder = make_sample(tmp_path, "123_456", difficulty=6.25)
    assert read_difficulty(folder) == 6.25
    (folder / "meta.json").write_text("not json", encoding="utf-8")
    assert read_difficulty(folder) == 0.0
    (folder / "meta.json").unlink()
    assert read_difficulty(folder) == 0.0


def test_set_key():
    assert set_key(Path("123456_7890")) == "123456"


def test_popularity_combines_downloads_and_likes():
    meta = {"playcount": 100, "favourite_count": 10}
    assert popularity(meta) == pytest.approx(math.log1p(100) + math.log1p(10))
    assert popularity(meta, "playcount") == 100.0
    assert popularity(meta, "favourite_count") == 10.0
    assert popularity({"rating": 8.5}, "rating") == 8.5
    with pytest.raises(ValueError):
        popularity(meta, "nonsense")


def test_select_charts_filters_difficulty_and_ranks_by_popularity(tmp_path):
    for name, difficulty, plays, likes in (
        ("111_1", 0.9, 500, 5),
        ("222_2", 5.0, 100, 50),
        ("333_3", 4.0, 900, 2),
        ("444_4", 9.0, 10000, 900),
    ):
        folder = make_sample(tmp_path, name, difficulty=difficulty)
        (folder / "meta.json").write_text(json.dumps({
            "difficultyrating": difficulty, "playcount": plays, "favourite_count": likes,
        }), encoding="utf-8")
    charts = find_charts(tmp_path)
    assert [folder.name for folder, _, _ in charts] == ["111_1", "222_2", "333_3", "444_4"]

    # Difficulty outliers (0.9 and 9.0) are removed.
    kept = select_charts(charts, min_difficulty=1.0, max_difficulty=8.0)
    assert sorted(folder.name for folder, _, _ in kept) == ["222_2", "333_3"]

    # top_n keeps the most-downloaded chart, even when it is above the star range.
    top = select_charts(charts, top_n=1, rank_by="playcount")
    assert [folder.name for folder, _, _ in top] == ["444_4"]
    likes = select_charts(charts, top_n=1, rank_by="favourite_count")
    assert [folder.name for folder, _, _ in likes] == ["444_4"]

    # No filters: order is preserved.
    assert [folder.name for folder, _, _ in select_charts(charts)] == [
        folder.name for folder, _, _ in charts
    ]


def test_find_charts_and_audio(tmp_path):
    first = make_sample(tmp_path, "111_1")
    make_sample(tmp_path, "222_2")
    (tmp_path / "empty").mkdir()
    charts = find_charts(tmp_path)
    assert [folder.name for folder, _, _ in charts] == ["111_1", "222_2"]
    assert find_audio(first).name == "a.mp3"


def test_find_charts_can_skip_the_audio_requirement(tmp_path):
    first = make_sample(tmp_path, "111_1")
    (first / "a.mp3").unlink()
    assert find_charts(tmp_path) == []
    charts = find_charts(tmp_path, require_audio=False)
    assert [folder.name for folder, _, _ in charts] == ["111_1"]
    assert charts[0][2] is None

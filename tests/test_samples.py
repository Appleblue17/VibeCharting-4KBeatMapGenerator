"""Tests for the shared local-sample helpers used by the training/generation CLIs."""
import json
from pathlib import Path

from vc4k.samples import find_audio, find_charts, parse_stem_strides, read_difficulty, set_key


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


def test_find_charts_and_audio(tmp_path):
    first = make_sample(tmp_path, "111_1")
    make_sample(tmp_path, "222_2")
    (tmp_path / "empty").mkdir()
    charts = find_charts(tmp_path)
    assert [folder.name for folder, _, _ in charts] == ["111_1", "222_2"]
    assert find_audio(first).name == "a.mp3"

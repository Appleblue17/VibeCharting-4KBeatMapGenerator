import tempfile
from pathlib import Path

import pytest

from vc4k.inference import GenerateRequest, build_skeleton
from vc4k.osu import load
from vc4k.timing import TimingSchedule


def test_build_skeleton_is_4k_mania():
    text = build_skeleton(
        "audio.mp3", 180.0, 123.0, 5.0,
        title="Song", artist="Artist", creator="VC4K",
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.osu"
        path.write_text(text, encoding="utf-8")
        beatmap = load(path)
        assert beatmap.is_mania
        assert beatmap.keycount == 4
        assert beatmap.uninherited_timing_points
        assert beatmap.hit_objects == []
        schedule = TimingSchedule.from_beatmap(beatmap)
        assert schedule.time_at(0.0) == 123.0
        assert abs(schedule.section_at_beat(0.0).ms_per_beat - (60000.0 / 180.0)) < 1e-6


def test_generate_request_modes_are_exclusive():
    with pytest.raises(ValueError):
        GenerateRequest(star=4.0).validate()
    audio = Path("a.mp3")
    chart = Path("a.osu")
    with pytest.raises(ValueError):
        GenerateRequest(star=4.0, audio=audio, chart=chart).validate()
    with pytest.raises(ValueError):
        GenerateRequest(star=4.0, audio=audio).validate()


def test_audio_mode_requires_positive_bpm():
    with pytest.raises(ValueError):
        GenerateRequest(star=4.0, audio=Path("a.mp3"), bpm=0).validate()


def test_generate_request_validates_bar_gate():
    audio = Path("a.mp3")
    assert GenerateRequest(star=4.0, audio=audio, bpm=180.0).bar_gate == 0.5
    with pytest.raises(ValueError):
        GenerateRequest(star=4.0, audio=audio, bpm=180.0, bar_gate=1.0).validate()
    with pytest.raises(ValueError):
        GenerateRequest(star=4.0, audio=audio, bpm=180.0, bar_gate_min_rows=-1).validate()

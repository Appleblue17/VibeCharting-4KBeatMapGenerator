import shutil

import numpy as np
import pytest
import soundfile as sf

from vc4k.audio import N_MELS, SAMPLE_RATE, load_mono, log_mel, log_mel_for_song, slot_times_ms
from vc4k.osu import parse
from vc4k.timing import TimingSchedule

OSU = """osu file format v14

[General]
AudioFilename: audio.mp3
Mode: 3

[Difficulty]
CircleSize:4

[TimingPoints]
0,500,4,2,0,60,1,0

[HitObjects]
"""


def schedule_of(text=OSU):
    return TimingSchedule.from_beatmap(parse(text))


def tone(freq, seconds=1.0, sr=SAMPLE_RATE):
    t = np.arange(int(seconds * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_slot_times_are_beat_aligned():
    schedule = schedule_of()
    times = slot_times_ms(schedule, 97)
    assert times[0] == 0
    assert times[48] == 500
    assert times[96] == 1000


def test_log_mel_shape_one_frame_per_time():
    y = tone(440.0)
    times = np.array([0.0, 250.0, 500.0])
    mel = log_mel(y, SAMPLE_RATE, times)
    assert mel.shape == (3, N_MELS)
    assert np.isfinite(mel).all()


def test_log_mel_spectral_peak_moves_with_frequency():
    times = np.array([100.0])
    low = log_mel(tone(200.0), SAMPLE_RATE, times).mean(axis=0)
    high = log_mel(tone(4000.0), SAMPLE_RATE, times).mean(axis=0)
    assert int(np.argmax(high)) > int(np.argmax(low))


def test_log_mel_zero_pads_out_of_range_times():
    y = tone(440.0, seconds=0.1)
    mel = log_mel(y, SAMPLE_RATE, np.array([-1000.0, 0.0, 10000.0]))
    assert mel.shape == (3, N_MELS)
    assert np.isfinite(mel).all()


def test_load_mono_falls_back_to_ffmpeg(tmp_path, monkeypatch):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "tone.wav"
    sf.write(str(path), tone(440.0, seconds=0.5), SAMPLE_RATE)

    def boom(*args, **kwargs):
        raise RuntimeError("simulated libsndfile failure")

    monkeypatch.setattr(sf, "read", boom)
    y, sr = load_mono(path)
    assert sr == SAMPLE_RATE
    assert len(y) > 0
    assert np.isfinite(y).all()


def test_log_mel_for_song_covers_audio(tmp_path):
    path = tmp_path / "tone.wav"
    sf.write(str(path), tone(440.0, seconds=2.0), SAMPLE_RATE)

    mel, times = log_mel_for_song(path, schedule_of())

    assert mel.shape[1] == N_MELS
    assert mel.shape[0] == len(times)
    assert mel.shape[0] == 192
    assert times[0] == 0
    assert times[-1] == 191 * 500 / 48
    assert np.all(np.diff(times) > 0)

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from vc4k.audio import SAMPLE_RATE, log_mel_for_song
from vc4k.dataset import examples_for_chart
from vc4k.evaluate import evaluate_tokens
from vc4k.osu import parse
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import from_ids
from vc4k.train import overfit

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

CHART = OSU + (
    "64,192,0,1,0,0:0:0:0:\n"
    "192,192,250,1,0,0:0:0:0:\n"
    "320,192,1000,1,0,0:0:0:0:\n"
    "448,192,2000,1,0,0:0:0:0:\n"
    "64,192,2250,1,0,0:0:0:0:\n"
)

BAND = 8
ENC_BAND = 64


def test_audio_to_chart_pipeline(tmp_path):
    path = tmp_path / "tone.wav"
    t = np.arange(4 * SAMPLE_RATE) / SAMPLE_RATE
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), SAMPLE_RATE)

    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel, _ = log_mel_for_song(path, schedule)

    example = examples_for_chart(beatmap, schedule, mel, n_bars=2)[0]
    assert example.mel.shape == (48 * 4 * 2, 80)

    model, history = overfit(
        example, steps=500, lr=5e-3, d_model=32, seed=0, band=BAND, enc_band=ENC_BAND
    )
    assert history[-1] < 0.05

    heads, states = model.generate(
        torch.tensor(example.mel[None], dtype=torch.float32),
        torch.tensor([[0.0]]),
        bars=example.n_bars,
        max_steps=20,
        meter=4,
        band=BAND,
        enc_band=ENC_BAND,
    )

    report = evaluate_tokens(from_ids(heads, states), from_ids(example.head_ids, example.state_ids))
    assert report.n_reference == 5
    assert report.overall == 1.0

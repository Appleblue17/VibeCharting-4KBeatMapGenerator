import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vc4k.dataset import examples_for_chart, whole_song_example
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
    "320,192,2000,1,0,0:0:0:0:\n"
)


def test_overfit_one_chart_memorises_tokens():
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(0).randn(48 * 4 * 2, 80).astype(np.float32)
    example = examples_for_chart(beatmap, schedule, mel, n_bars=2)[0]

    model, history = overfit(example, steps=400, lr=5e-3, d_model=32, seed=0, band=8, enc_band=64)

    assert history[-1] < 0.05, history[-5:]
    assert history[-1] < history[0]

    heads, states = model.generate(
        torch.tensor(example.mel[None], dtype=torch.float32),
        torch.tensor([[0.0]]),
        max_steps=20,
        meter=4,
        band=8,
        enc_band=64,
    )
    assert heads == example.head_ids
    assert [tuple(s) for s in states] == [tuple(s) for s in example.state_ids]

    report = evaluate_tokens(from_ids(heads, states), from_ids(example.head_ids, example.state_ids))
    assert report.overall == 1.0


def test_whole_song_overfit_memorises_tokens():
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(1).randn(48 * 4 * 2, 80).astype(np.float32)
    example = whole_song_example(beatmap, schedule, mel)
    assert example.bar_slots is not None

    model, history = overfit(example, steps=400, lr=5e-3, d_model=32, seed=0, band=16, enc_band=64)

    assert history[-1] < 0.05, history[-5:]
    heads, states = model.generate(
        torch.tensor(example.mel[None], dtype=torch.float32),
        torch.tensor([[0.0]]),
        max_steps=len(example.head_ids) + 4,
        meter=example.meter,
        band=16,
        enc_band=64,
        bar_slots=example.bar_slots,
    )
    assert heads == example.head_ids
    assert [tuple(s) for s in states] == [tuple(s) for s in example.state_ids]

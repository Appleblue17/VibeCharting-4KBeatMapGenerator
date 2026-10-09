import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vc4k.dataset import examples_for_chart, whole_song_example
from vc4k.evaluate import evaluate_tokens
from vc4k.osu import parse
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import from_ids
from vc4k.train import (
    batch_loss,
    build_model,
    class_weights,
    overfit,
    resolve_device,
    train_steps,
)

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


def test_resolve_device_passes_explicit_values_through():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in ("cpu", "cuda")


def tiny_example():
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(0).randn(48 * 4 * 2, 80).astype(np.float32)
    return examples_for_chart(beatmap, schedule, mel, n_bars=2)[0]


def test_train_steps_reports_micro_batch_mean_loss():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    before = float(batch_loss(model, example, 'cpu', band=8, enc_band=64)[0].detach())
    history = train_steps(model, [example], steps=1, lr=1e-3, band=8, enc_band=64,
                          accum=1, device='cpu')
    assert len(history) == 1
    assert history[0] == pytest.approx(before, rel=1e-5)


def test_train_steps_accumulation_keeps_one_history_entry_per_step():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    history = train_steps(model, [example], steps=2, lr=1e-3, band=8, enc_band=64,
                          accum=3, device='cpu')
    assert len(history) == 2
    assert all(value == value for value in history)  # finite, not NaN


def test_state_input_preserves_column_identity():
    model = build_model(d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4, dropout=0.0)
    left = torch.tensor([[[1, 0, 0, 0]]])    # tap in column 0
    right = torch.tensor([[[0, 0, 0, 1]]])   # tap in column 3 (same multiset, different column)
    assert not torch.allclose(model._state_input(left), model._state_input(right))
    same = torch.tensor([[[1, 0, 0, 0]]])
    assert torch.allclose(model._state_input(left), model._state_input(same))


def test_generate_temperature_is_deterministic_per_seed_and_valid():
    from vc4k.model import HEAD_BAR
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(3).randn(48 * 4 * 2, 80).astype(np.float32)
    example = whole_song_example(beatmap, schedule, mel)
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4, dropout=0.0,
                        n_mels=80)
    kwargs = dict(max_steps=6, meter=example.meter, band=8, enc_band=32,
                  bar_slots=example.bar_slots, temperature=1.0, top_k=4)
    first, _ = model.generate(torch.tensor(example.mel[None], dtype=torch.float32),
                              torch.tensor([[0.0]]), seed=11, **kwargs)
    second, _ = model.generate(torch.tensor(example.mel[None], dtype=torch.float32),
                               torch.tensor([[0.0]]), seed=11, **kwargs)
    assert first == second                      # same seed -> same sample
    assert first[0] == HEAD_BAR                 # still a valid stream
    greedy, _ = model.generate(torch.tensor(example.mel[None], dtype=torch.float32),
                               torch.tensor([[0.0]]), max_steps=6, meter=example.meter, band=8,
                               enc_band=32, bar_slots=example.bar_slots)
    assert greedy[0] == HEAD_BAR


def test_pick_next_can_forbid_eos():
    from vc4k.model import HEAD_BAR, HEAD_EOS
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4, dropout=0.0)
    head_logits = torch.full((1, 1, model.head_vocab), -10.0)
    head_logits[0, -1, HEAD_EOS] = 100.0   # EOS is by far the most likely token
    head_logits[0, -1, HEAD_BAR] = 5.0
    state_logits = torch.zeros(1, 1, 4, 5)
    assert model._pick_next(head_logits, state_logits, max_pos=192)[0] == HEAD_EOS
    assert model._pick_next(head_logits, state_logits, max_pos=192, forbid_eos=True)[0] != HEAD_EOS


def test_generate_min_bars_defers_eos():
    from vc4k.model import HEAD_BAR, HEAD_EOS
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(1).randn(48 * 4 * 2, 80).astype(np.float32)
    example = whole_song_example(beatmap, schedule, mel)
    model, _ = overfit(example, steps=400, lr=5e-3, d_model=32, seed=0, band=16, enc_band=64)
    mel_t = torch.tensor(example.mel[None], dtype=torch.float32)
    difficulty = torch.tensor([[0.0]])

    free, _ = model.generate(
        mel_t, difficulty, max_steps=len(example.head_ids) + 8, meter=example.meter,
        band=16, enc_band=64, bar_slots=example.bar_slots,
    )
    assert HEAD_EOS in free                                   # the memorised stream stops itself
    bars_before = free[: free.index(HEAD_EOS)].count(HEAD_BAR)
    assert bars_before == example.n_bars

    forced, _ = model.generate(
        mel_t, difficulty, max_steps=len(example.head_ids) + 40, meter=example.meter,
        band=16, enc_band=64, bar_slots=example.bar_slots,
        max_bars=example.n_bars + 2, min_bars=example.n_bars + 2,
    )
    if HEAD_EOS in forced:                                    # EOS may only appear later now
        assert forced[: forced.index(HEAD_EOS)].count(HEAD_BAR) >= example.n_bars + 2


def test_class_weights_favour_rare_classes_anchored_on_the_majority():
    weights = class_weights(torch.tensor([100.0, 1.0, 0.0]), power=0.5, max_weight=10.0)
    assert float(weights[0]) == 1.0                       # majority stays at 1
    assert float(weights[1]) == pytest.approx(10.0)       # rare up-weighted by sqrt(ratio)
    assert float(weights[2]) == 1.0                       # unseen keeps the default


def test_class_weights_clip_runaway_weights():
    weights = class_weights(torch.tensor([1_000_000.0, 1.0]), power=1.0, max_weight=10.0)
    assert float(weights.max()) <= 10.0


def test_batch_loss_accepts_class_weights():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    head_weight = torch.ones(model.head_vocab)
    state_weight = torch.ones(5)
    weighted = batch_loss(model, example, 'cpu', band=8, enc_band=64,
                          head_weight=head_weight, state_weight=state_weight)[0]
    assert float(weighted.detach()) == float(weighted.detach())  # finite, not NaN

def test_evaluate_examples_samples_by_default():
    """The F1 report must be measured under sampling, not greedy (greedy is a fixed template)."""
    import argparse
    import importlib.util
    from pathlib import Path

    cli = Path(__file__).resolve().parent.parent / "scripts" / "train_stage1.py"
    spec = importlib.util.spec_from_file_location("train_stage1_cli", cli)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    calls = []
    original = model.generate

    def recording_generate(*f_args, **kwargs):
        calls.append(kwargs)
        return original(*f_args, **kwargs)

    model.generate = recording_generate
    args = argparse.Namespace(
        device="cpu", band=8, enc_band=32, eval_examples=1,
        eval_temperature=1.0, eval_top_k=0, eval_seed=0, eval_fixed_length=False,
    )
    module.evaluate_examples(model, [example], args, count=1)
    assert len(calls) == 1
    assert calls[0]["temperature"] == 1.0
    assert calls[0]["top_k"] == 0
    assert calls[0]["seed"] == 0


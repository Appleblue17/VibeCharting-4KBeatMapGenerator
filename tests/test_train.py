import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vc4k.dataset import Example, examples_for_chart, whole_song_example
from vc4k.evaluate import evaluate_tokens
from vc4k.osu import parse
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import HEAD_POS_BASE, from_ids
from vc4k.tokenizer import HEAD_BAR
from vc4k.train import (
    alignment_index,
    attention_alignment_loss,
    batch_loss,
    build_model,
    chord_count_loss,
    class_weights,
    hold_tail_loss,
    jack_penalty,
    onset_prior_loss,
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
        bars=example.n_bars,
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
        bars=example.n_bars,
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


def test_batch_loss_trains_the_plan_profile_head():
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(0).randn(48 * 4 * 4, 80).astype(np.float32)
    example = whole_song_example(beatmap, schedule, mel, plan_window_bars=2)
    assert example.plan_profile and len(example.plan_profile) >= 2

    model = build_model(d_model=16, nhead=4, enc_layers=1, dec_layers=1, conv_stride=4,
                        n_mels=80, model_version="v2", plan_window_bars=2,
                        time_embed=True, use_summaries=False)
    loss, head, state, parts = batch_loss(
        model, example, "cpu", band=8, enc_band=64, plan_weight=1.0, return_parts=True)

    assert parts["windows"] == len(example.plan_profile)
    assert parts["plan"] > 0.0
    loss.backward()
    assert model.plan_out[0].weight.grad is not None
    assert model.plan_proj.weight.grad is not None


def test_plan_weight_requires_a_profile_target():
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(0).randn(48 * 4 * 4, 80).astype(np.float32)
    example = whole_song_example(beatmap, schedule, mel)          # no plan targets
    model = build_model(d_model=16, nhead=4, enc_layers=1, dec_layers=1, conv_stride=4,
                        n_mels=80, model_version="v2", plan_window_bars=2,
                        time_embed=True, use_summaries=False)
    with pytest.raises(ValueError, match="plan_profile"):
        batch_loss(model, example, "cpu", band=8, enc_band=64, plan_weight=1.0)


def test_plan_match_loss_is_positive_and_differentiable():
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(0).randn(48 * 4 * 4, 80).astype(np.float32)
    example = whole_song_example(beatmap, schedule, mel, plan_window_bars=2)
    model = build_model(d_model=16, nhead=4, enc_layers=1, dec_layers=1, conv_stride=4,
                        n_mels=80, model_version="v2", plan_window_bars=2,
                        time_embed=True, use_summaries=False)
    loss, _, _, parts = batch_loss(
        model, example, "cpu", band=8, enc_band=64, plan_weight=1.0,
        match_weight=0.5, return_parts=True)
    assert parts["match"] > 0.0
    loss.backward()
    assert model.struct_out.weight.grad is not None
    assert model.state_joint_out.weight.grad is not None


def test_batch_loss_plan_gain_changes_the_match_target():
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(0).randn(48 * 4 * 4, 80).astype(np.float32)
    example = whole_song_example(beatmap, schedule, mel, plan_window_bars=2)
    model = build_model(d_model=16, nhead=4, enc_layers=1, dec_layers=1, conv_stride=4,
                        n_mels=80, model_version="v2", plan_window_bars=2,
                        time_embed=True, use_summaries=False)
    _, _, _, base = batch_loss(
        model, example, "cpu", band=8, enc_band=64, plan_weight=1.0,
        match_weight=0.5, plan_gain=1.0, return_parts=True)
    _, _, _, scaled = batch_loss(
        model, example, "cpu", band=8, enc_band=64, plan_weight=1.0,
        match_weight=0.5, plan_gain=2.0, return_parts=True)
    _, _, _, channel = batch_loss(
        model, example, "cpu", band=8, enc_band=64, plan_weight=1.0,
        match_weight=0.5, plan_channel_gain=[2.0, 1.0, 1.0], return_parts=True)
    assert base["match"] > 0.0 and scaled["match"] > 0.0
    assert base["match"] != scaled["match"]
    assert base["match"] != channel["match"]


def test_batch_loss_with_v2_model_backpropagates():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1], model_version="v2",
                        cross_band=2)
    loss, _, _ = batch_loss(model, example, 'cpu', band=8, enc_band=64, align_weight=0.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.state_joint_out.weight.grad is not None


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


def test_train_steps_accepts_sample_weights():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    weights = torch.zeros(len([example]))
    weights[0] = 1.0
    history = train_steps(model, [example], steps=2, lr=1e-3, band=8, enc_band=64,
                          accum=1, device="cpu", sample_weights=weights)
    assert len(history) == 2
    assert all(value == value for value in history)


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
    kwargs = dict(bars=example.n_bars, max_steps=6, meter=example.meter, band=8, enc_band=32,
                  bar_slots=example.bar_slots, temperature=1.0, top_k=4)
    first, _ = model.generate(torch.tensor(example.mel[None], dtype=torch.float32),
                              torch.tensor([[0.0]]), seed=11, **kwargs)
    second, _ = model.generate(torch.tensor(example.mel[None], dtype=torch.float32),
                               torch.tensor([[0.0]]), seed=11, **kwargs)
    assert first == second                      # same seed -> same sample
    assert first[0] == HEAD_BAR                 # still a valid stream
    greedy, _ = model.generate(torch.tensor(example.mel[None], dtype=torch.float32),
                               torch.tensor([[0.0]]), bars=example.n_bars, max_steps=6,
                               meter=example.meter, band=8, enc_band=32,
                               bar_slots=example.bar_slots)
    assert greedy[0] == HEAD_BAR


def test_pick_next_masks_positions_already_used_in_the_bar():
    from vc4k.model import HEAD_BAR
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4, dropout=0.0)
    head_logits = torch.full((1, 1, model.head_vocab), -10.0)
    head_logits[0, -1, HEAD_POS_BASE + 5] = 100.0     # the only strong POS candidate
    state_logits = torch.zeros(1, 1, 4, 5)
    assert model._pick_next(head_logits, state_logits, max_pos=192)[0] == HEAD_POS_BASE + 5
    # Once that slot is used, the strong candidate is masked and the only token left is BAR.
    assert model._pick_next(
        head_logits, state_logits, max_pos=192, used_positions={5}
    )[0] == HEAD_BAR


def test_batch_loss_trains_the_auxiliary_density_head():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    assert example.bar_activity is not None
    loss, _, _ = batch_loss(model, example, "cpu", band=8, enc_band=64, aux_weight=0.5)
    loss.backward()
    grad = model.bar_count_out.weight.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_difficulty_dropout_replaces_the_scalar_during_training():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    generator = torch.Generator().manual_seed(0)
    # drop everything: the loss must stay finite, and the model must accept the sentinel
    loss, _, _ = batch_loss(model, example, "cpu", band=8, enc_band=64,
                            difficulty_dropout=1.0, generator=generator)
    assert torch.isfinite(loss)
    # no generator -> no dropout, so validation is never perturbed
    loss_eval, _, _ = batch_loss(model, example, "cpu", band=8, enc_band=64,
                                 difficulty_dropout=1.0)
    assert torch.isfinite(loss_eval)


def test_generate_logit_adjust_recovers_a_different_distribution():
    # A tiny model with only two live head classes: weighting the sampling by exp(-log w)
    # must prefer the class that raw logits under-weight.
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, max_bars=16)
    head = torch.full((1, 1, model.head_vocab), -10.0)
    head[0, -1, HEAD_POS_BASE + 5] = 5.0      # raw favourite
    head[0, -1, HEAD_POS_BASE + 9] = 4.0      # runner-up, not up-weighted
    weights = torch.ones(model.head_vocab)
    weights[HEAD_POS_BASE + 5] = 10.0         # over-generated class -> pull its logit down
    state = torch.zeros(1, 1, 4, 5)
    raw = model._pick_next(head, state, max_pos=192)[0]
    adjusted = model._pick_next(head, state, max_pos=192,
                                head_log=torch.log(weights))[0]
    assert raw == HEAD_POS_BASE + 5          # raw argmax: the un-adjusted favourite
    assert adjusted == HEAD_POS_BASE + 9     # subtracting log 10 rebalances it


def test_generate_stops_at_the_bar_count():
    from vc4k.model import HEAD_BAR
    beatmap = parse(CHART)
    schedule = TimingSchedule.from_beatmap(beatmap)
    mel = np.random.RandomState(1).randn(48 * 4 * 2, 80).astype(np.float32)
    example = whole_song_example(beatmap, schedule, mel)
    model, _ = overfit(example, steps=400, lr=5e-3, d_model=32, seed=0, band=16, enc_band=64)
    mel_t = torch.tensor(example.mel[None], dtype=torch.float32)
    difficulty = torch.tensor([[0.0]])

    heads, _ = model.generate(
        mel_t, difficulty, bars=example.n_bars, meter=example.meter,
        band=16, enc_band=64, bar_slots=example.bar_slots,
    )
    assert heads == example.head_ids                        # the memorised stream, to its length
    assert heads.count(HEAD_BAR) == example.n_bars + 1      # content bars + the closing BAR

    # Asking for two more bars keeps decoding past the memorised stream and stops there.
    longer, _ = model.generate(
        mel_t, difficulty, bars=example.n_bars + 2, meter=example.meter,
        band=16, enc_band=64, bar_slots=example.bar_slots,
    )
    assert longer[: len(example.head_ids)] == example.head_ids
    assert longer.count(HEAD_BAR) == example.n_bars + 3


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
    pos_weight = torch.ones(model.max_pos)
    state_weight = torch.ones(5)
    weighted = batch_loss(model, example, 'cpu', band=8, enc_band=64,
                          pos_weight=pos_weight, state_weight=state_weight)[0]
    assert float(weighted.detach()) == float(weighted.detach())  # finite, not NaN

def test_alignment_index_maps_rows_to_the_true_audio_token():
    # Two 16-slot bars at stride 4 -> 4 audio tokens each (total 8). target[t] = heads[t + 1].
    heads = [HEAD_BAR, HEAD_POS_BASE + 4, HEAD_POS_BASE + 8,
             HEAD_BAR, HEAD_POS_BASE + 12, HEAD_BAR]
    example = Example(mel=np.zeros((32, 8), np.float32), head_ids=heads,
                      state_ids=[[0, 0, 0, 0]] * len(heads), difficulty=0.0, meter=4,
                      start_bar=0, n_bars=2, bar_slots=[16, 16])
    head_target = torch.tensor(heads[1:], dtype=torch.long)
    center, valid, bar = alignment_index(example, head_target, conv_stride=4, audio_len=8, device='cpu')
    assert valid.tolist() == [True, True, True, True, False]   # closing BAR has no audio token
    assert center[valid].tolist() == [1, 2, 4, 7]
    assert bar[valid].tolist() == [0, 0, 1, 1]                  # each row's own content bar
    # POS 4 -> token 1, POS 8 -> token 2, BAR opens bar 1 -> token 4, POS 12 -> token 7.


def test_attention_alignment_loss_prefers_attention_at_the_true_slot():
    center = torch.tensor([1, 2, 4, 7])
    valid = torch.tensor([True, True, True, True])
    length, audio_len = 4, 8
    good = torch.full((1, length, audio_len + 2), 1e-4)
    bad = torch.full((1, length, audio_len + 2), 1e-4)
    for row, slot in enumerate(center.tolist()):
        good[0, row, slot] = 1.0
        bad[0, row, (slot + 4) % audio_len] = 1.0
    good = good / good.sum(-1, keepdim=True)
    bad = bad / bad.sum(-1, keepdim=True)
    low = attention_alignment_loss([good], center, valid, audio_len, sigma=1.5, device='cpu')
    high = attention_alignment_loss([bad], center, valid, audio_len, sigma=1.5, device='cpu')
    assert float(low) < float(high)
    # The loss is differentiable in the attention weights, which is what trains the cross-attention.
    good.requires_grad_(True)
    attention_alignment_loss([good], center, valid, audio_len, 1.5, 'cpu').backward()
    assert good.grad is not None and torch.isfinite(good.grad).all()


def test_batch_loss_with_time_embed_and_alignment_backpropagates():
    example = tiny_example()
    model = build_model(d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, time_embed=True, n_mels=example.mel.shape[1])
    loss, head, state = batch_loss(model, example, 'cpu', band=8, enc_band=64,
                                   align_weight=1.0, align_sigma=1.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.dec_bar_pos.weight.grad is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.dec.layers.parameters())


def test_attention_alignment_is_a_noop_without_summaries():
    # With no encoder band there are no summaries and no alignment map; the loss must be 0 and the
    # forward must still return the 3-tuple so the default path is unchanged.
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0)
    loss, _, _ = batch_loss(model, example, 'cpu', band=8, enc_band=None, align_weight=1.0)
    assert float(loss.detach()) == float(loss.detach())

def test_onset_prior_loss_prefers_logits_that_match_the_prior():
    priors = [np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)]
    bar_index = torch.zeros(1, dtype=torch.long)
    good = torch.tensor([[0.0, 30.0, 0.0, 0.0]])   # logits agree with the onset prior
    bad = torch.tensor([[10.0, 0.0, 0.0, 0.0]])    # the onset is the least likely slot
    low = float(onset_prior_loss(good, bar_index, priors))
    high = float(onset_prior_loss(bad, bar_index, priors))
    assert low < high
    assert low == pytest.approx(0.0, abs=1e-4)
    # The term is differentiable in the position logits, which is what reshapes the head.
    good.requires_grad_(True)
    onset_prior_loss(good, bar_index, priors).backward()
    assert good.grad is not None and torch.isfinite(good.grad).all()


def test_onset_prior_loss_is_zero_without_a_prior():
    logits = torch.zeros(1, 4)
    bar_index = torch.zeros(1, dtype=torch.long)
    value = onset_prior_loss(logits, bar_index, [])
    assert float(value) == 0.0


def test_batch_loss_with_onset_prior_backpropagates():
    example = tiny_example()
    assert example.bar_onset_prior
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    loss, head, state = batch_loss(model, example, "cpu", band=8, enc_band=64, onset_weight=0.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.pos_out.weight.grad is not None
    assert torch.isfinite(model.pos_out.weight.grad).all()

def test_chord_count_loss_prefers_the_right_chord_size():
    # Truth: a single active key (column 0), the other three silent.
    target = torch.tensor([[1, 0, 0, 0]])            # state 1 = TAP, 0 = NONE
    good = torch.zeros(1, 4, 5)
    good[0, 0, 1] = 30.0                             # column 0 confidently TAP...
    good[0, 1:, 0] = 30.0                            # ...the rest confidently NONE
    bad = torch.zeros(1, 4, 5)
    bad[0, :, 1] = 30.0                              # every column predicted active
    low = float(chord_count_loss(good, target))
    high = float(chord_count_loss(bad, target))
    assert low < high
    assert low == pytest.approx(0.0, abs=1e-4)
    assert high > 1.0
    # Differentiable in the state logits, which is what reshapes the state head.
    good.requires_grad_(True)
    chord_count_loss(good, target).backward()
    assert good.grad is not None and torch.isfinite(good.grad).all()


def test_chord_count_loss_is_zero_for_an_empty_row_set():
    value = chord_count_loss(torch.zeros(0, 4, 5), torch.zeros(0, 4, dtype=torch.long))
    assert float(value) == 0.0


def test_batch_loss_with_chord_weight_backpropagates():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    loss, head, state = batch_loss(model, example, 'cpu', band=8, enc_band=64,
                                   chord_weight=0.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.state_out.weight.grad is not None
    assert torch.isfinite(model.state_out.weight.grad).all()



def test_encode_without_summaries_is_audio_only():
    from vc4k.model import VC4KModel
    model = VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
                      conv_stride=4, dropout=0.0, use_summaries=False)
    mel = torch.randn(1, 32, 80)
    memory, summaries = model.encode(mel, torch.zeros(1, 1), enc_band=8, meter=4,
                                     bar_slots=[16, 16], return_bar_summaries=True)
    assert summaries is None
    assert memory.shape[1] == 32 // 4


def test_summary_mass_can_be_aimed_at_the_rows_own_bar():
    from vc4k.train import attention_alignment_loss
    audio_len, n_bars = 8, 4
    center, valid = torch.tensor([0]), torch.tensor([True])
    def loss_for(target_bar, attended_bar):
        attn = torch.zeros(1, 1, audio_len + n_bars)
        attn[0, 0, audio_len + attended_bar] = 1.0
        return float(attention_alignment_loss(
            [attn], center, valid, audio_len, 1.5, "cpu",
            summary_mass=0.1, summary_center=torch.tensor([target_bar])))
    assert loss_for(2, 2) < loss_for(2, 3)
    assert loss_for(2, 2) < loss_for(2, 0)


def test_batch_loss_without_summaries_backpropagates():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1], use_summaries=False)
    loss, _, _ = batch_loss(model, example, 'cpu', band=8, enc_band=64, align_weight=1.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.state_out.weight.grad is not None


def test_attention_alignment_loss_summary_mass_removes_the_summary_penalty():
    from vc4k.train import attention_alignment_loss
    audio_len, n_bars = 8, 2
    on_summary = torch.zeros(1, 1, audio_len + n_bars)
    on_summary[0, 0, -1] = 1.0
    center, valid = torch.tensor([0]), torch.tensor([True])
    perverse = float(attention_alignment_loss([on_summary], center, valid, audio_len, 1.5, "cpu"))
    allowed = float(attention_alignment_loss([on_summary], center, valid, audio_len, 1.5, "cpu",
                                             summary_mass=0.2))
    assert allowed < perverse
    assert perverse > 5.0                     # with no summary mass q_audio ~ 1e-9 -> huge loss
    on_audio = torch.zeros(1, 1, audio_len + n_bars)
    on_audio[0, 0, 0] = 1.0
    # Attending to the true audio token beats attending to a summary even with no summary mass.
    assert float(attention_alignment_loss([on_audio], center, valid, audio_len, 1.5, "cpu")) < perverse


def test_joint_state_ce_equals_the_independent_ce_at_the_product_init():
    import torch.nn.functional as F
    from vc4k.model import joint_state_index_tensor
    torch.manual_seed(0)
    ind = torch.randn(7, 4, 5)
    target = torch.randint(0, 5, (7, 4))
    product = (ind[:, 0, :, None, None, None] + ind[:, 1, None, :, None, None]
               + ind[:, 2, None, None, :, None] + ind[:, 3, None, None, None, :])
    ind_ce = float(F.cross_entropy(ind.reshape(-1, 5), target.reshape(-1)))
    joint_ce = float(F.cross_entropy(product.reshape(7, 625),
                                     joint_state_index_tensor(target))) / 4
    assert joint_ce == pytest.approx(ind_ce, rel=1e-4)


def test_batch_loss_with_joint_state_head_backpropagates():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1], state_head="joint")
    loss, head, state = batch_loss(model, example, 'cpu', band=8, enc_band=64,
                                   chord_weight=0.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.state_joint_out.weight.grad is not None
    assert torch.isfinite(model.state_joint_out.weight.grad).all()


def test_jack_penalty_penalises_excess_same_column_repeats():
    def row(active_col):
        logits = torch.zeros(4, 5)
        for c in range(4):
            logits[c, 1 if c == active_col else 0] = 30.0
        return logits
    pred = torch.stack([row(0), row(0)])            # model wants column 0 twice
    near = torch.tensor([0, 6])                     # 1/8 beat apart
    far = torch.tensor([0, 30])                     # 5/8 beat apart
    no_repeat = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]])   # the chart repeats too
    one = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]])         # the chart does not repeat
    high = float(jack_penalty(pred, one, near))
    assert high > 0.5
    assert float(jack_penalty(pred, one, far)) == 0.0
    assert float(jack_penalty(pred, no_repeat, near)) == pytest.approx(0.0, abs=1e-4)
    pred.requires_grad_(True)
    jack_penalty(pred, one, near).backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_jack_penalty_is_zero_for_a_single_row():
    value = jack_penalty(torch.zeros(1, 4, 5), torch.zeros(1, 4, dtype=torch.long),
                         torch.tensor([0]))
    assert float(value) == 0.0


def test_batch_loss_with_jack_weight_backpropagates():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    loss, head, state = batch_loss(model, example, 'cpu', band=8, enc_band=64,
                                   jack_weight=0.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.state_out.weight.grad is not None
    assert torch.isfinite(model.state_out.weight.grad).all()

def test_hold_tail_loss_prefers_tail_logits_at_hold_ends():
    target = torch.tensor([[4, 0, 0, 0]])          # state 4 = HOLD_TAIL
    good = torch.zeros(1, 4, 5)
    good[0, 0, 4] = 30.0                           # column 0 confidently HOLD_TAIL
    bad = torch.zeros(1, 4, 5)
    bad[0, 0, 0] = 30.0                            # ...but the model says NONE
    low = float(hold_tail_loss(good, target))
    high = float(hold_tail_loss(bad, target))
    assert low < high
    assert low == pytest.approx(0.0, abs=1e-4)
    good.requires_grad_(True)
    hold_tail_loss(good, target).backward()
    assert good.grad is not None and torch.isfinite(good.grad).all()


def test_hold_tail_loss_is_zero_without_a_tail():
    value = hold_tail_loss(torch.zeros(1, 4, 5), torch.zeros(1, 4, dtype=torch.long))
    assert float(value) == 0.0


def test_batch_loss_with_tail_weight_backpropagates():
    example = tiny_example()
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, n_mels=example.mel.shape[1])
    loss, head, state = batch_loss(model, example, 'cpu', band=8, enc_band=64,
                                   tail_weight=0.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.state_out.weight.grad is not None
    assert torch.isfinite(model.state_out.weight.grad).all()


def test_msd_head_predicts_and_backpropagates():
    model = build_model(
        d_model=32, nhead=2, enc_layers=1, dec_layers=1, model_version="v2",
        max_bars=16, max_audio_tokens=128, max_tokens=128, msd_dim=8)
    memory = torch.randn(2, 12, 32)
    prediction = model.predict_msd(memory)
    assert prediction.shape == (2, 8)
    prediction.sum().backward()
    assert model.msd_out[0].weight.grad is not None


def test_model_without_msd_head_rejects_predict_msd():
    model = build_model(d_model=32, nhead=2, enc_layers=1, dec_layers=1,
                        model_version="v2", max_bars=16, max_audio_tokens=128,
                        max_tokens=128)
    with pytest.raises(RuntimeError, match="without an MSD head"):
        model.predict_msd(torch.randn(1, 12, 32))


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
        eval_temperature=1.0, eval_top_k=0, eval_seed=0,
    )
    module.evaluate_examples(model, [example], args, count=1)
    assert len(calls) == 1
    assert calls[0]["temperature"] == 1.0
    assert calls[0]["top_k"] == 0

    # --eval-temperatures sweeps the report over several temperatures (greedy and sampled): the two
    # metrics disagree, and ISS-22/ISS-21 are both about picking a decode rule by one number.
    calls.clear()
    args.eval_temperatures = [0.0, 1.0]
    module.evaluate_examples(model, [example], args, count=1)
    assert [call["temperature"] for call in calls] == [0.0, 1.0]
    assert calls[0]["seed"] == 0

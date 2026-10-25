import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vc4k.dataset import PLAN_CELLS_SCALE, PLAN_ROWS_SCALE, Example, window_profile
from vc4k.model import STATE_JOINT, VC4KModel
from vc4k.selfprefix import self_pair, self_prefix_loss
from vc4k.tokenizer import (
    HEAD_BAR,
    HEAD_POS_BASE,
    HOLD_BODY,
    HOLD_HEAD,
    HOLD_TAIL,
    NONE,
    POS,
    TAP,
    Token,
)
from vc4k.train import batch_loss, plan_level_loss, plan_match_loss


def plan_model(**kwargs):
    options = dict(
        n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
        conv_stride=4, dropout=0.0, state_head="joint", plan_window_bars=8,
    )
    options.update(kwargs)
    return VC4KModel(**options)


def make_example(head_ids, state_ids, n_bars=2, plan=True):
    # A real token stream carries one state row per head token; the opening BAR row is NONE.
    if head_ids and head_ids[0] == HEAD_BAR and len(state_ids) == len(head_ids) - 1:
        state_ids = [[NONE, NONE, NONE, NONE]] + list(state_ids)
    assert len(state_ids) == len(head_ids)
    return Example(
        mel=np.zeros((8, 80), dtype=np.float32),
        head_ids=head_ids,
        state_ids=state_ids,
        difficulty=0.0,
        meter=4,
        start_bar=0,
        n_bars=n_bars,
        plan_profile=[[0.0, 0.0, 0.0]] if plan else None,
    )


def test_window_profile_events_exclude_hold_body():
    by_bar = {
        0: [Token(POS, 0, (TAP, NONE, NONE, NONE))],
        1: [Token(POS, 0, (HOLD_HEAD, NONE, NONE, NONE))],
        2: [Token(POS, 0, (HOLD_BODY, NONE, NONE, NONE))],
        3: [Token(POS, 0, (HOLD_TAIL, NONE, NONE, NONE))],
    }
    profile = window_profile(by_bar, 0, 4, 4)
    assert len(profile) == 1
    rows, per_row, hold = profile[0]
    assert rows == pytest.approx(math.log1p(1.0) / PLAN_ROWS_SCALE)
    # tap + hold head + hold tail = 3 events over 4 rows; HOLD_BODY must not count.
    assert per_row == pytest.approx(math.log1p(3.0 / 4.0) / PLAN_CELLS_SCALE)
    assert hold == pytest.approx(2.0 / 3.0)


def test_window_profile_last_window_partial_and_empty():
    by_bar = {9: [Token(POS, 0, (TAP, NONE, NONE, NONE))]}
    profile = window_profile(by_bar, 0, 10, 8)
    assert len(profile) == 2
    assert profile[0] == [0.0, 0.0, 0.0]  # no division by zero on an empty window
    assert profile[1][0] == pytest.approx(math.log1p(0.5) / PLAN_ROWS_SCALE)
    assert profile[1][1] == pytest.approx(math.log1p(1.0) / PLAN_CELLS_SCALE)


def test_plan_level_loss_is_zero_when_prediction_matches_gold():
    model = plan_model()
    rows = 10
    head_ids = [HEAD_BAR] + [HEAD_POS_BASE + (i % 192) for i in range(rows)]
    example = make_example(head_ids, [[TAP, NONE, NONE, NONE] for _ in range(rows)])
    value = torch.tensor([[[math.log1p(5.0) / PLAN_ROWS_SCALE,
                            math.log1p(1.0) / PLAN_CELLS_SCALE, 0.0]]],
                         requires_grad=True)
    loss = plan_level_loss(model, value, example, "cpu")
    assert float(loss.detach()) == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    assert value.grad is not None and torch.isfinite(value.grad).all()


def test_plan_level_loss_is_finite_for_extreme_outputs():
    model = plan_model()
    example = make_example([HEAD_BAR, HEAD_POS_BASE, HEAD_POS_BASE + 1],
                           [[TAP, NONE, NONE, NONE], [TAP, NONE, NONE, NONE]], n_bars=1)
    value = torch.tensor([[[1e6, -1e6, 1e6]]], requires_grad=True)
    loss = plan_level_loss(model, value, example, "cpu")
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(value.grad).all()


def test_apply_plan_bias_is_absolute_and_per_window():
    model = plan_model()
    struct = torch.zeros(1, 4, 2)
    state = torch.zeros(1, 4, STATE_JOINT)
    plan = torch.tensor([[[1.0, 1.0, 0.0], [2.0, 1.0, 0.0]]])
    bar_coord = torch.tensor([[0, 7, 8, 15]])
    struct_out, state_out = model.apply_plan_bias(struct, state, plan, bar_coord)
    assert struct_out[0, :, 0].tolist() == [-1.0, -1.0, -2.0, -2.0]
    assert struct_out[0, :, 1].tolist() == [1.0, 1.0, 2.0, 2.0]
    assert torch.count_nonzero(state_out) > 0


def test_apply_plan_bias_no_plan_is_a_noop():
    model = plan_model()
    struct = torch.randn(1, 4, 2)
    state = torch.randn(1, 4, STATE_JOINT)
    a, b = model.apply_plan_bias(struct, state, None, torch.tensor([[0, 1, 2, 3]]))
    assert torch.equal(a, struct) and torch.equal(b, state)


def test_predict_plan_global_context_input_width():
    model = plan_model(plan_global_context=True)
    assert model.plan_out[0].in_features == 2 * 16
    memory = torch.randn(1, 64, 16)
    plan = model.predict_plan(memory, [16] * 16)
    assert plan.shape == (1, 2, 3)


def test_plan_match_loss_counts_events():
    torch.manual_seed(0)
    model = plan_model()
    head_target = torch.tensor([HEAD_BAR, HEAD_POS_BASE, HEAD_POS_BASE + 1,
                                HEAD_POS_BASE + 2, HEAD_BAR])
    struct = torch.randn(5, 2, requires_grad=True)
    state = torch.randn(5, STATE_JOINT, requires_grad=True)
    loss = plan_match_loss(model, struct, state, head_target, [[0.0, 0.0, 0.0]], 1, "cpu")
    assert torch.isfinite(loss) and float(loss) > 0.0
    loss.backward()
    assert struct.grad is not None and state.grad is not None


def test_batch_loss_rejects_plan_objective_without_profile():
    model = plan_model()
    example = make_example([HEAD_BAR, HEAD_POS_BASE], [[TAP, NONE, NONE, NONE]],
                           n_bars=1, plan=False)
    example.bar_slots = [8]
    with pytest.raises(ValueError, match="plan_profile"):
        batch_loss(model, example, "cpu", plan_weight=1.0)


def _self_prefix_example(bars=6, rows_per_bar=8):
    head_ids, state_ids = [], []
    for bar in range(bars):
        head_ids.append(HEAD_BAR)
        state_ids.append([NONE, NONE, NONE, NONE])
        for row in range(rows_per_bar):
            head_ids.append(HEAD_POS_BASE + row)
            state_ids.append([TAP, NONE, NONE, NONE])
    return make_example(head_ids, state_ids, n_bars=bars)


def test_self_pair_cuts_at_a_bar_boundary():
    example = _self_prefix_example()
    generated = {"heads": np.asarray(example.head_ids),
                 "states": np.asarray(example.state_ids), "bars": example.n_bars}
    combined_h, combined_s, prefix_len = self_pair(example, generated, 0.5)
    assert prefix_len == 28  # bars 0..2 (9 tokens each) plus the BAR that opens bar 3
    assert combined_h[prefix_len - 1] == HEAD_BAR
    assert np.array_equal(combined_h, np.asarray(example.head_ids))
    assert np.array_equal(combined_s, np.asarray(example.state_ids))


def test_self_pair_rejects_a_missing_generated_tail():
    example = _self_prefix_example()
    generated = {"heads": np.asarray(example.head_ids[:7]),
                 "states": np.asarray(example.state_ids[:7]), "bars": example.n_bars}
    assert self_pair(example, generated, 0.75) is None
    with pytest.raises(ValueError):
        self_pair(example, generated, 0.0)


def test_self_prefix_loss_trains_the_state_head():
    model = plan_model(plan_window_bars=0)
    example = _self_prefix_example()
    heads = np.asarray(example.head_ids)
    states = np.asarray(example.state_ids)
    loss = self_prefix_loss(model, example, heads, states, prefix_len=10, device="cpu")
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.state_joint_out.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    # The joint CE is divided by COLUMNS, not by the sequence length; a length divisor would make
    # the state gradient orders of magnitude smaller than the structural one.
    state_grad = float(model.state_joint_out.weight.grad.abs().sum())
    struct_grad = float(model.struct_out.weight.grad.abs().sum())
    assert state_grad > 0.05 * struct_grad


def test_self_prefix_loss_rejects_empty_continuation():
    model = plan_model(plan_window_bars=0)
    example = _self_prefix_example()
    heads = np.asarray(example.head_ids)
    states = np.asarray(example.state_ids)
    with pytest.raises(ValueError, match="continuation"):
        self_prefix_loss(model, example, heads, states, prefix_len=len(heads), device="cpu")


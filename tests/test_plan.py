import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vc4k.dataset import PLAN_CELLS_SCALE, PLAN_ROWS_SCALE, Example, window_profile
from vc4k.model import STATE_JOINT, VC4KModel, load_state
from vc4k.selfprefix import contrastive_repetition_loss, self_pair, self_prefix_loss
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


def test_add_plan_embedding_is_per_window_and_zero_is_noop():
    model = plan_model()
    x = torch.zeros(1, 4, 16)
    plan = torch.tensor([[[1.0, 1.0, 0.0], [2.0, 1.0, 0.0]]])
    bar_coord = torch.tensor([[0, 7, 8, 15]])
    out = model._add_plan_embedding(x, plan, bar_coord)
    assert not torch.allclose(out, x)
    assert torch.allclose(out[0, 0], out[0, 1])
    assert torch.allclose(out[0, 2], out[0, 3])
    assert not torch.allclose(out[0, 0], out[0, 2])
    zero = model._add_plan_embedding(x, torch.zeros_like(plan), bar_coord)
    assert torch.allclose(zero, x)


def test_forward_applies_plan_without_time_embed():
    """The plan path must not depend on whether the model uses musical position embeddings.

    The v3/v4a.4 checkpoint has time_embed=True, but a plan model without it would otherwise
    discard the plan in teacher-forced forward while the cached generation path still applied it.
    """
    torch.manual_seed(0)
    model = plan_model()
    model.eval()
    mel = torch.zeros(1, 8, 80)
    memory = torch.randn(1, 4, 16)
    difficulty = torch.zeros(1, 1)
    heads = torch.tensor([[HEAD_BAR, HEAD_POS_BASE, HEAD_BAR]])
    states = torch.zeros(1, 3, 4, dtype=torch.long)
    zero_plan = torch.zeros(1, 1, 3)
    strong_plan = torch.tensor([[[1.0, 1.0, 0.0]]])
    with torch.no_grad():
        no_plan_struct, _, _ = model(
            mel, heads, states, difficulty, memory=memory, plan=zero_plan)
        strong_struct, _, _ = model(
            mel, heads, states, difficulty, memory=memory, plan=strong_plan)
    assert not torch.allclose(no_plan_struct, strong_struct)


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


def test_load_state_migrates_old_plan_bias_checkpoint():
    model = plan_model()
    state = model.state_dict()
    state["plan_bias_scale"] = torch.ones(3)
    state.pop("plan_proj.weight")
    state.pop("plan_proj.bias")
    load_state(model, state, allow_plan_migration=True)


def test_plan_match_loss_window_mask_is_respected():
    model = plan_model()
    heads = torch.tensor([HEAD_BAR] + [HEAD_POS_BASE] * 8 +
                         [HEAD_BAR] + [HEAD_POS_BASE] * 8)
    struct = torch.randn(heads.numel(), 2, requires_grad=True)
    state = torch.randn(heads.numel(), STATE_JOINT, requires_grad=True)
    profile = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    loss = plan_match_loss(
        model, struct, state, heads, profile, 2, "cpu",
        mask=torch.zeros(heads.numel(), dtype=torch.bool),
        window_valid=torch.tensor([False, False]))
    assert float(loss.detach()) == 0.0


def test_generate_calls_plan_embedding(monkeypatch):
    """Both generation paths must apply the plan embedding, including the gain."""
    torch.manual_seed(0)
    model = plan_model()
    model.eval()
    seen = []
    original = model._add_plan_embedding

    def wrapped(x, plan, bar_coord, plan_gain=1.0, plan_channel_gain=None):
        seen.append((plan is not None, bar_coord is not None, plan_gain))
        return original(x, plan, bar_coord, plan_gain=plan_gain,
                        plan_channel_gain=plan_channel_gain)

    monkeypatch.setattr(model, "_add_plan_embedding", wrapped)
    for use_cache in (True, False):
        seen.clear()
        model.generate(
            torch.zeros(1, 8, 80), torch.zeros(1, 1), bars=4, bar_slots=[16] * 4,
            temperature=0, plan=torch.ones(1, 1, 3), plan_gain=2.0,
            plan_channel_gain=[2.0, 1.0, 1.0], use_cache=use_cache)
        assert seen and all(has_plan and has_coord for has_plan, has_coord, _ in seen)
        assert all(gain == 2.0 for _, _, gain in seen)


def test_plan_channel_gain_scales_only_the_selected_channel():
    torch.manual_seed(0)
    model = plan_model()
    with torch.no_grad():
        model.plan_proj.weight.fill_(0.25)
        model.plan_proj.bias.zero_()
    x = torch.zeros(1, 4, 16)
    bar_coord = torch.zeros(1, 4, dtype=torch.long)
    plan = torch.tensor([[[1.0, 2.0, 3.0]]])
    base = model._add_plan_embedding(x, plan, bar_coord)
    row_scaled = model._add_plan_embedding(
        x, plan, bar_coord, plan_channel_gain=[2.0, 1.0, 1.0])
    assert torch.allclose(row_scaled - base, torch.full_like(base, 0.25))
    with pytest.raises(ValueError, match="one value per plan channel"):
        model._add_plan_embedding(x, plan, bar_coord, plan_channel_gain=[2.0, 1.0])


def test_plan_gain_scales_the_projection():
    torch.manual_seed(0)
    model = plan_model()
    with torch.no_grad():
        model.plan_proj.weight.fill_(0.25)
        model.plan_proj.bias.zero_()
    x = torch.zeros(1, 4, 16)
    bar_coord = torch.zeros(1, 4, dtype=torch.long)
    plan = torch.ones(1, 1, 3)
    base = model._add_plan_embedding(x, plan, bar_coord, plan_gain=1.0)
    scaled = model._add_plan_embedding(x, plan, bar_coord, plan_gain=3.0)
    assert torch.allclose(scaled, 3.0 * base)
    zero = model._add_plan_embedding(x, plan, bar_coord, plan_gain=0.0)
    assert torch.count_nonzero(zero) == 0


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



def test_self_pair_can_use_a_cut_index_and_generated_continuation():
    example = _self_prefix_example()
    generated_h = np.asarray(example.head_ids).copy()
    generated_s = np.asarray(example.state_ids).copy()
    # Change the generated continuation after bar 3; the prefix through bar 2 stays shared.
    for index, head in enumerate(generated_h):
        if index > 28 and head >= HEAD_POS_BASE:
            generated_s[index] = [NONE, TAP, NONE, NONE]
    generated = {"heads": generated_h, "states": generated_s, "bars": example.n_bars}

    positive = self_pair(example, generated, cut=3, continuation="human")
    negative = self_pair(example, generated, cut=3, continuation="generated")
    assert positive is not None and negative is not None
    assert positive[2] == negative[2]
    assert np.array_equal(negative[0], generated_h)
    assert not np.array_equal(positive[1], negative[1])


def test_self_prefix_loss_returns_a_length_normalised_nll():
    model = plan_model(plan_window_bars=0)
    example = _self_prefix_example()
    heads = np.asarray(example.head_ids)
    states = np.asarray(example.state_ids)
    loss, nll = self_prefix_loss(
        model, example, heads, states, prefix_len=10, device="cpu", return_nll=True)
    assert torch.isfinite(loss) and torch.isfinite(nll)
    assert float(nll.detach()) > 0.0


def test_contrastive_repetition_loss_prefers_the_human_tail():
    good = contrastive_repetition_loss(torch.tensor(0.2), torch.tensor(1.2), margin=0.5)
    bad = contrastive_repetition_loss(torch.tensor(1.2), torch.tensor(0.2), margin=0.5)
    assert float(good) == 0.0
    assert float(bad) == pytest.approx(1.5)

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


def test_self_prefix_loss_applies_plan_and_trains_the_embedding():
    """The self-prefix branch must condition on the plan and train the plan projection."""
    torch.manual_seed(0)
    model = plan_model()
    with torch.no_grad():
        model.plan_out[0].weight.zero_()
        model.plan_out[0].bias.zero_()
        model.plan_out[2].weight.zero_()
        model.plan_out[2].bias.copy_(torch.tensor([1.0, 1.0, 0.0]))
    example = _self_prefix_example()
    example.bar_slots = [16] * example.n_bars
    heads = np.asarray(example.head_ids)
    states = np.asarray(example.state_ids)
    with torch.no_grad():
        original_weight = model.plan_proj.weight.detach().clone()
        original_bias = model.plan_proj.bias.detach().clone()
        model.plan_proj.weight.zero_()
        model.plan_proj.bias.zero_()
    loss_without_plan = self_prefix_loss(
        model, example, heads, states, prefix_len=10, device="cpu")
    with torch.no_grad():
        model.plan_proj.weight.copy_(original_weight)
        model.plan_proj.bias.copy_(original_bias)
    loss_with_plan = self_prefix_loss(
        model, example, heads, states, prefix_len=10, device="cpu")
    assert not torch.allclose(loss_without_plan, loss_with_plan)
    model.zero_grad()
    loss_with_plan.backward()
    grad = model.plan_proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert float(grad.abs().sum()) > 0.0


def test_self_prefix_loss_match_term_is_finite_and_reaches_the_decoder():
    """The match term must use the conditioning plan and add a gradient to the logits."""
    torch.manual_seed(0)
    model = plan_model()
    example = _self_prefix_example()
    example.bar_slots = [16] * example.n_bars
    heads = np.asarray(example.head_ids)
    states = np.asarray(example.state_ids)
    loss = self_prefix_loss(
        model, example, heads, states, prefix_len=10, device="cpu", match_weight=0.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.struct_out.weight.grad is not None
    assert float(model.struct_out.weight.grad.abs().sum()) > 0.0


def test_self_prefix_loss_plan_gain_changes_the_conditioning():
    torch.manual_seed(0)
    model = plan_model()
    example = _self_prefix_example()
    example.bar_slots = [16] * example.n_bars
    heads = np.asarray(example.head_ids)
    states = np.asarray(example.state_ids)
    base = self_prefix_loss(
        model, example, heads, states, prefix_len=10, device="cpu",
        match_weight=0.5, plan_gain=0.0)
    scaled = self_prefix_loss(
        model, example, heads, states, prefix_len=10, device="cpu",
        match_weight=0.5, plan_gain=2.0)
    channel = self_prefix_loss(
        model, example, heads, states, prefix_len=10, device="cpu",
        match_weight=0.5, plan_channel_gain=[2.0, 1.0, 1.0])
    assert torch.isfinite(base) and torch.isfinite(scaled) and torch.isfinite(channel)
    assert not torch.allclose(base, scaled)
    assert not torch.allclose(base, channel)


def test_self_prefix_loss_rejects_empty_continuation():
    model = plan_model(plan_window_bars=0)
    example = _self_prefix_example()
    heads = np.asarray(example.head_ids)
    states = np.asarray(example.state_ids)
    with pytest.raises(ValueError, match="continuation"):
        self_prefix_loss(model, example, heads, states, prefix_len=len(heads), device="cpu")


import pytest

torch = pytest.importorskip("torch")

import torch.nn as nn

from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE
from vc4k.v2 import V2Model
from vc4k.v2.attention import banded_cross_attention


def tiny_v2(cross_band=3):
    return V2Model(d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                   dropout=0.0, n_mels=80, cross_band=cross_band)


def test_v2_forward_shapes_and_backward():
    model = tiny_v2()
    mel = torch.randn(1, 32, 80)
    heads = torch.tensor([[HEAD_BAR, HEAD_POS_BASE, HEAD_POS_BASE + 4, HEAD_BAR]])
    states = torch.randint(0, 5, (1, 4, 4))
    struct, pos, state = model(mel, heads, states, torch.zeros(1, 1), meter=4, bar_slots=[8, 8])
    assert struct.shape == (1, 4, 2)
    assert pos.shape == (1, 4, model.max_pos)
    assert state.shape == (1, 4, 625)
    state.sum().backward()
    assert model.state_joint_out.weight.grad is not None


def test_v2_band_centres_follow_the_musical_position():
    model = tiny_v2(cross_band=2)
    heads = torch.tensor([[HEAD_BAR, HEAD_POS_BASE, HEAD_POS_BASE + 4, HEAD_BAR]])
    centers = model._band_centers(heads, [8, 8], 4, 8)
    assert centers.tolist() == [[0, 0, 1, 2]]


def test_v2_cross_attention_ignores_keys_outside_the_band():
    attention = nn.MultiheadAttention(16, 2, dropout=0.0, batch_first=True)
    query = torch.randn(1, 1, 16)
    memory = torch.randn(1, 20, 16)
    centers = torch.tensor([[10]])
    base = banded_cross_attention(attention, query, memory, memory, centers, 2)
    far = memory.clone()
    far[0, 0] += 100.0                       # outside [8, 12]
    assert torch.allclose(base, banded_cross_attention(attention, query, far, far, centers, 2),
                          atol=1e-6)
    near = memory.clone()
    near[0, 10] += 100.0                     # inside the window
    assert not torch.allclose(
        base, banded_cross_attention(attention, query, near, near, centers, 2))


def test_v2_cached_generate_matches_uncached():
    model = tiny_v2()
    mel = torch.randn(1, 32, 80)
    cached = model.generate(mel, torch.zeros(1, 1), bars=2, meter=4, bar_slots=[16, 16],
                            temperature=1.0, seed=0, use_cache=True)
    plain = model.generate(mel, torch.zeros(1, 1), bars=2, meter=4, bar_slots=[16, 16],
                           temperature=1.0, seed=0, use_cache=False)
    assert cached == plain


def _centers_spanning(length, memory):
    centers = (torch.arange(length) * (memory - 1) // (length - 1)).clamp(0, memory - 1)
    return centers.view(1, length)


def test_v2_sdpa_and_gather_windows_agree():
    """The chunked-SDPA and per-query-gather kernels compute the same softmax over the same keys."""
    from vc4k.v2.attention import _window_gather, _window_sdpa

    attention = nn.MultiheadAttention(16, 2, dropout=0.0, batch_first=True)
    batch, heads, length, memory, dim, band = 1, 2, 200, 300, 8, 5
    q = torch.randn(batch, heads, length, dim)
    k = torch.randn(batch, heads, memory, dim)
    v = torch.randn(batch, heads, memory, dim)
    # Centres span the whole memory, so both clamps and both band edges are exercised.
    centers = _centers_spanning(length, memory)
    gather = _window_gather(attention, q, k, v, centers, band, attention.out_proj)
    sdpa = _window_sdpa(attention, q, k, v, centers, band, attention.out_proj)
    assert torch.allclose(gather, sdpa, atol=1e-5)


def test_v2_sdpa_path_ignores_keys_outside_the_band():
    from vc4k.v2.attention import _window_sdpa

    attention = nn.MultiheadAttention(16, 2, dropout=0.0, batch_first=True)
    length, memory, band = 160, 240, 4
    q = torch.randn(1, 2, length, 8)
    memory_tensor = torch.randn(1, 2, memory, 8)
    centers = ((torch.arange(length) // 2) + 20).clamp(0, memory - 1).view(1, length)
    base = _window_sdpa(attention, q, memory_tensor, memory_tensor, centers, band,
                        attention.out_proj)
    # Every key at least band+1 away from every centre must be irrelevant.
    distance = (torch.arange(memory).view(1, -1) - centers.view(-1, 1)).abs()
    far = memory_tensor.clone()
    far[:, :, (distance > band).all(dim=0)] += 100.0
    assert torch.allclose(
        base,
        _window_sdpa(attention, q, far, far, centers, band, attention.out_proj),
        atol=1e-5)


def test_apply_rotary_depends_only_on_the_relative_offset():
    from vc4k.attention import apply_rotary

    torch.manual_seed(0)
    query = torch.randn(1, 2, 8, 16)
    key = torch.randn(1, 2, 8, 16)
    positions = torch.arange(8)
    base = apply_rotary(query, positions) @ apply_rotary(key, positions).transpose(-1, -2)
    shifted = apply_rotary(query, positions + 100) @ apply_rotary(
        key, positions + 100).transpose(-1, -2)
    assert torch.allclose(base, shifted, atol=1e-5)
    # Moving only one side must change the scores; otherwise the test above is vacuous.
    one_sided = apply_rotary(query, positions) @ apply_rotary(
        key, positions + 1).transpose(-1, -2)
    assert not torch.allclose(base, one_sided, atol=1e-5)


def test_v2_rope_has_no_position_tables_and_fewer_parameters():
    plain = tiny_v2()
    rotary = V2Model(d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                     dropout=0.0, n_mels=80, cross_band=3, rope=True)
    assert rotary.enc_pos is None and rotary.dec_pos is None
    assert plain.enc_pos is not None and plain.dec_pos is not None
    assert (sum(p.numel() for p in rotary.parameters())
            < sum(p.numel() for p in plain.parameters()))


def test_v2_rope_cached_generate_matches_uncached():
    model = V2Model(d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                    dropout=0.0, n_mels=80, cross_band=3, rope=True)
    mel = torch.randn(1, 32, 80)
    cached = model.generate(mel, torch.zeros(1, 1), bars=2, meter=4, band=4, enc_band=8,
                            bar_slots=[16, 16], temperature=1.0, seed=0, use_cache=True)
    plain = model.generate(mel, torch.zeros(1, 1), bars=2, meter=4, band=4, enc_band=8,
                           bar_slots=[16, 16], temperature=1.0, seed=0, use_cache=False)
    assert cached == plain


def test_warm_start_copies_shared_and_zero_initialises_new_layers():
    from vc4k.model import stack_depth, warm_start_state, zero_init_layers

    old = V2Model(d_model=16, nhead=2, enc_layers=2, dec_layers=2, conv_stride=4,
                  cross_band=3, rope=False)
    new = V2Model(d_model=16, nhead=2, enc_layers=3, dec_layers=3, conv_stride=4,
                  cross_band=3, rope=True)
    report = warm_start_state(new, old.state_dict())
    assert report["loaded"] > 0
    assert "enc_pos.weight" in report["skipped"] and "dec_pos.weight" in report["skipped"]
    assert stack_depth(old.state_dict(), "enc") == 2
    zero_init_layers(new.enc, 2)
    zero_init_layers(new.dec, 2)
    assert torch.allclose(new.enc.layers[0].linear1.weight, old.enc.layers[0].linear1.weight)
    assert torch.equal(new.enc.layers[2].linear2.weight,
                       torch.zeros_like(new.enc.layers[2].linear2.weight))
    assert torch.equal(new.dec.layers[2].multihead_attn.out_proj.weight,
                       torch.zeros_like(new.dec.layers[2].multihead_attn.out_proj.weight))


def test_v2_plan_head_shape_and_zero_init_injection():
    model = V2Model(d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                    dropout=0.0, n_mels=80, cross_band=3, plan_window_bars=2)
    mel = torch.randn(1, 32, 80)
    memory = model.encode(mel, torch.zeros(1, 1), enc_band=8, meter=4, bar_slots=[8, 8, 8, 8])
    plan = model.predict_plan(memory, [8, 8, 8, 8])
    assert plan.shape == (1, 2, 3)
    assert float(model.plan_proj.weight.detach().abs().sum()) == 0.0
    heads = torch.tensor([[HEAD_BAR, HEAD_POS_BASE, HEAD_POS_BASE + 4, HEAD_BAR]])
    states = torch.randint(0, 5, (1, 4, 4))
    zeros = torch.zeros(1, 2, 3)
    with torch.no_grad():
        explicit = model(mel, heads, states, torch.zeros(1, 1), meter=4, bar_slots=[8, 8, 8, 8],
                         plan=zeros)
        predicted = model(mel, heads, states, torch.zeros(1, 1), meter=4, bar_slots=[8, 8, 8, 8])
    # The projection starts at zero, so the plan is a no-op before training.
    for left, right in zip(explicit, predicted):
        assert torch.allclose(left, right, atol=1e-6)
    with torch.no_grad():
        model.plan_proj.weight.normal_(0.0, 0.1)
        model.plan_proj.bias.normal_(0.0, 0.1)
        trained = model(mel, heads, states, torch.zeros(1, 1), meter=4, bar_slots=[8, 8, 8, 8],
                        plan=zeros)
    assert not torch.allclose(trained[0], predicted[0], atol=1e-4)


def test_v2_logit_plan_bias_is_active_at_init_and_centred_per_song():
    model = V2Model(d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                    dropout=0.0, n_mels=80, cross_band=3, plan_window_bars=2,
                    plan_inject="logits")
    mel = torch.randn(1, 32, 80)
    heads = torch.tensor([[HEAD_BAR, HEAD_POS_BASE, HEAD_POS_BASE + 4, HEAD_BAR]])
    states = torch.randint(0, 5, (1, 4, 4))
    constant = torch.tensor([[[0.7, 0.9, 0.1], [0.7, 0.9, 0.1]]])
    varying = torch.tensor([[[0.6, 0.8, 0.1], [0.9, 1.0, 0.2]]])
    kwargs = dict(meter=4, bar_slots=[8, 8, 8, 8])
    with torch.no_grad():
        flat = model(mel, heads, states, torch.zeros(1, 1), plan=constant, **kwargs)
        same_shift = model(mel, heads, states, torch.zeros(1, 1),
                           plan=constant + 0.2, **kwargs)
        shifted = model(mel, heads, states, torch.zeros(1, 1), plan=varying, **kwargs)
    # A constant plan is centred to zero: adding a constant level must not change anything.
    for left, right in zip(flat, same_shift):
        assert torch.allclose(left, right, atol=1e-6)
    # A varying plan must move the decision logits, with no training at all.
    assert not torch.allclose(flat[0], shifted[0], atol=1e-4)
    assert not torch.allclose(flat[2], shifted[2], atol=1e-4)
    # Scale starts at 1, so the path is active from step 0.
    assert model.plan_bias_scale.tolist() == [1.0, 1.0, 1.0]


def test_v2_plan_cached_decode_matches_uncached():
    model = V2Model(d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                    dropout=0.0, n_mels=80, cross_band=3, plan_window_bars=2)
    with torch.no_grad():
        model.plan_proj.weight.normal_(0.0, 0.1)
        model.plan_proj.bias.normal_(0.0, 0.1)
    mel = torch.randn(1, 32, 80)
    cached = model.generate(mel, torch.zeros(1, 1), bars=2, meter=4, bar_slots=[16, 16],
                            temperature=1.0, seed=0, use_cache=True)
    plain = model.generate(mel, torch.zeros(1, 1), bars=2, meter=4, bar_slots=[16, 16],
                           temperature=1.0, seed=0, use_cache=False)
    assert cached == plain


def test_v2_banded_cross_attention_dispatches_to_sdpa_for_long_rows(monkeypatch):
    from vc4k.v2 import attention as attention_module

    used = []
    original = attention_module._window_sdpa
    monkeypatch.setattr(attention_module, "_window_sdpa",
                        lambda *a, **k: used.append(True) or original(*a, **k))
    attention = nn.MultiheadAttention(16, 2, dropout=0.0, batch_first=True)
    length = attention_module._SDPA_MIN_ROWS
    query = torch.randn(1, length, 16)
    memory = torch.randn(1, 120, 16)
    centers = _centers_spanning(length, 120)
    banded_cross_attention(attention, query, memory, memory, centers, 4)
    assert used, "long row counts must use the chunked SDPA path"


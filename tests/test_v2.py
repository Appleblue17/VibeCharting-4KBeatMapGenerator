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

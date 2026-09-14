import pytest

torch = pytest.importorskip("torch")

from vc4k.model import VC4KModel
from vc4k.tokenizer import HEAD_BAR, HEAD_EOS


def tiny_model():
    return VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4, dropout=0.0)


def test_forward_shapes_and_backward():
    model = tiny_model()
    mel = torch.randn(2, 64, 80)
    head_in = torch.randint(0, model.head_vocab, (2, 12))
    head_in[:, 0] = HEAD_BAR
    state_in = torch.randint(0, 5, (2, 12, 4))
    difficulty = torch.rand(2, 1)

    head_logits, state_logits = model(mel, head_in, state_in, difficulty)

    assert head_logits.shape == (2, 12, model.head_vocab)
    assert state_logits.shape == (2, 12, 4, 5)

    (head_logits.sum() + state_logits.sum()).backward()
    assert any(p.grad is not None for p in model.parameters())


def test_encode_downsamples_by_conv_stride():
    model = tiny_model()
    mel = torch.randn(1, 32, 80)
    memory = model.encode(mel, torch.zeros(1, 1))
    assert memory.shape[1] == 8


def test_generate_starts_with_bar_and_respects_step_limit():
    model = tiny_model()
    mel = torch.randn(1, 32, 80)
    heads, states = model.generate(mel, torch.zeros(1, 1), max_steps=5, meter=4)

    assert heads[0] == HEAD_BAR
    assert len(heads) <= 6
    assert len(states) == len(heads)
    if HEAD_EOS in heads:
        assert heads[-1] == HEAD_EOS

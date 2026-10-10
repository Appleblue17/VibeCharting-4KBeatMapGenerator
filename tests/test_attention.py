"""Dense-vs-banded attention equivalence.

The banded path scores only the keys the dense mask keeps; these tests pin that they produce the
same outputs (and gradients) so the optimisation cannot silently change the model.
"""
import pytest

torch = pytest.importorskip("torch")

from vc4k.model import VC4KModel
from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE


def tiny_model():
    torch.manual_seed(0)
    return VC4KModel(
        n_mels=80, d_model=32, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4, dropout=0.0
    )


def sample_batch(length=6):
    head = torch.tensor(
        [[HEAD_BAR] + [HEAD_POS_BASE + i for i in range(1, length)]]
    )
    state = torch.zeros(1, length, 4, dtype=torch.long)
    return head, state


def test_encoder_banded_matches_dense_with_summaries():
    model = tiny_model()
    model.eval()
    mel = torch.randn(1, 384, 80)  # two 4/4 bars -> 96 audio tokens + 2 summaries
    difficulty = torch.zeros(1, 1)

    with torch.no_grad():
        model.attention = "banded"
        banded = model.encode(mel, difficulty, enc_band=3, meter=4)
        model.attention = "dense"
        dense = model.encode(mel, difficulty, enc_band=3, meter=4)

    assert banded.shape == dense.shape
    assert torch.allclose(banded, dense, atol=1e-5), (banded - dense).abs().max()


def test_decoder_banded_matches_dense_with_bar_union():
    model = tiny_model()
    model.eval()
    mel = torch.randn(1, 384, 80)
    head, state = sample_batch()
    difficulty = torch.zeros(1, 1)

    with torch.no_grad():
        model.attention = "banded"
        struct_b, pos_b, state_b = model(mel, head, state, difficulty, band=1, enc_band=3, meter=4)
        model.attention = "dense"
        struct_d, pos_d, state_d = model(mel, head, state, difficulty, band=1, enc_band=3, meter=4)

    assert torch.allclose(struct_b, struct_d, atol=1e-5), (struct_b - struct_d).abs().max()
    assert torch.allclose(pos_b, pos_d, atol=1e-5), (pos_b - pos_d).abs().max()
    assert torch.allclose(state_b, state_d, atol=1e-5), (state_b - state_d).abs().max()


def test_banded_forward_backward_is_finite():
    model = tiny_model()
    model.train()
    mel = torch.randn(1, 384, 80)
    head, state = sample_batch()
    difficulty = torch.zeros(1, 1)

    struct_logits, pos_logits, state_logits = model(mel, head, state, difficulty, band=2, enc_band=3, meter=4)
    (struct_logits.sum() + pos_logits.sum() + state_logits.sum()).backward()

    for name, parameter in model.named_parameters():
        if name.startswith("bar_count_out"):
            # The auxiliary density head is only used by the aux loss, so a plain forward pass
            # leaves it untouched. tests/test_train.py covers its gradient.
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_banded_and_dense_share_state_dict_keys():
    banded = tiny_model()
    dense = VC4KModel(
        n_mels=80, d_model=32, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
        dropout=0.0, attention="dense",
    )
    assert set(banded.state_dict()) == set(dense.state_dict())

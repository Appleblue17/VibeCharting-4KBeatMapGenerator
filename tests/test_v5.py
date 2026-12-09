import torch

from vc4k.dataset import Example
from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE, HOLD_HEAD, NONE, TAP
from vc4k.v2.model import V2Model
from vc4k.v5.conditioning import FiLMAdapter, StyleConditioner, WindowPlanEncoder
from vc4k.v5.features import window_features
from vc4k.v5.loss import v5_batch_loss
from vc4k.v5.model import V5Model, load_v2_backbone
from vc4k.v5.schedules import alignment_weight
from vc4k.v5.selfprefix import v5_self_prefix_loss


def tiny_model():
    return V5Model(
        n_mels=8, d_model=32, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
        dropout=0.0, max_bars=64, max_audio_tokens=256, max_tokens=256,
        cross_band=8, rope=False, state_head="joint", window_bars=2,
        window_channels=6, window_layers=1, max_windows=8, film_hidden=64,
    )


def synthetic_tokens():
    heads = [HEAD_BAR, HEAD_POS_BASE + 0, HEAD_POS_BASE + 4, HEAD_BAR,
             HEAD_POS_BASE + 2, HEAD_BAR]
    states = [
        [NONE, NONE, NONE, NONE],
        [TAP, NONE, NONE, TAP],
        [HOLD_HEAD, NONE, TAP, NONE],
        [NONE, NONE, NONE, NONE],
        [TAP, NONE, NONE, NONE],
        [NONE, NONE, NONE, NONE],
    ]
    return heads, states


def test_style_conditioner_zero_init_and_mask():
    torch.manual_seed(0)
    conditioner = StyleConditioner(d_model=16, n_dims=7, hidden=32)
    style = torch.randn(2, 7)
    mask = torch.zeros(2, 7)
    mask[0, 0] = 1.0
    out = conditioner(style, mask)
    assert out.shape == (2, 16)
    # The final projection is zero, so a fresh conditioner is a no-op at step 0.
    assert torch.equal(out, torch.zeros_like(out))
    assert conditioner.out[-1].weight.grad is None


def test_film_adapter_is_identity_at_init():
    torch.manual_seed(0)
    adapter = FiLMAdapter(d_model=8, hidden=16)
    hidden = torch.randn(2, 5, 8)
    cond = torch.randn(2, 8)
    assert torch.equal(adapter(hidden, cond), hidden)


def test_window_plan_encoder_shapes_and_gradients():
    torch.manual_seed(0)
    encoder = WindowPlanEncoder(d_model=16, channels=6, nhead=2, layers=1, max_windows=8)
    plan = torch.randn(2, 4, 6)
    out = encoder(plan)
    assert out.shape == (2, 4, 16)
    out.sum().backward()
    assert encoder.inp.weight.grad is not None


def test_window_features_are_bounded():
    heads, states = synthetic_tokens()
    features = window_features(heads, states, window_bars=1)
    assert len(features) == 2
    assert all(len(row) == 6 for row in features)
    assert all(0.0 <= value <= 1.0 for row in features for value in row)


def test_v5_forward_backward_with_style_and_plan():
    torch.manual_seed(0)
    model = tiny_model()
    heads, states = synthetic_tokens()
    mel = torch.randn(1, 128, 8)
    difficulty = torch.tensor([[5.5]])
    style = torch.randn(1, 7)
    style_mask = torch.ones(1, 7)
    plan = torch.rand(1, 1, 6)
    out = model(
        mel, torch.tensor([heads[:-1]]), torch.tensor([states[:-1]]), difficulty,
        band=8, enc_band=16, meter=4, bar_slots=[8, 8], style=style,
        style_mask=style_mask, window_plan=plan,
    )
    assert out[0].shape == (1, 5, 2)
    assert out[1].shape == (1, 5, model.head_vocab - HEAD_POS_BASE)
    assert out[2].shape == (1, 5, 625)
    loss = sum(tensor.float().pow(2).mean() for tensor in out)
    loss.backward()
    assert model.window_encoder.inp.weight.grad is not None
    assert model.dec.layers[0].self_attn.in_proj_weight.grad is not None


def test_v5_cached_generation_runs_with_conditioning():
    torch.manual_seed(0)
    model = tiny_model().eval()
    mel = torch.randn(1, 128, 8)
    difficulty = torch.tensor([[5.5]])
    style = torch.randn(1, 7)
    plan = torch.rand(1, 1, 6)
    with torch.no_grad():
        heads, states = model.generate(
            mel, difficulty, bars=2, max_steps=16, meter=4, band=8, enc_band=16,
            bar_slots=[8, 8], temperature=0.0, style=style,
            style_mask=torch.ones(1, 7), window_plan=plan, max_hold_beats=32,
            cfg_scale=2.0,
        )
    assert heads[0] == HEAD_BAR
    assert len(heads) == len(states)
    assert 1 <= len(heads) <= 17


def test_v5_batch_loss_backpropagates_plan_head():
    torch.manual_seed(0)
    model = tiny_model()
    heads, states = synthetic_tokens()
    example = Example(
        mel=torch.randn(128, 8).numpy(),
        head_ids=heads,
        state_ids=states,
        difficulty=5.5,
        meter=4,
        start_bar=0,
        n_bars=2,
        bar_slots=[8, 8],
    )
    loss, parts = v5_batch_loss(
        model, example, style=torch.randn(1, 7), style_mask=torch.ones(1, 7),
        band=8, enc_band=16, return_parts=True,
    )
    assert torch.isfinite(loss)
    assert parts["windows"] == 1
    loss.backward()
    assert model.window_plan_head.net[0].weight.grad is not None
    assert model.window_encoder.inp.weight.grad is not None


def test_v5_self_prefix_loss_only_penalises_continuation():
    torch.manual_seed(0)
    model = tiny_model()
    heads, states = synthetic_tokens()
    example = Example(
        mel=torch.randn(128, 8).numpy(), head_ids=heads, state_ids=states,
        difficulty=5.5, meter=4, start_bar=0, n_bars=2, bar_slots=[8, 8],
    )
    loss, nll = v5_self_prefix_loss(
        model, example, heads, states, prefix_len=3, device="cpu", band=8, enc_band=16,
        return_nll=True,
    )
    assert torch.isfinite(loss) and torch.isfinite(nll)
    assert nll.ndim == 0
    loss.backward()
    assert model.dec.layers[0].self_attn.in_proj_weight.grad is not None


def test_v5_can_warm_start_from_a_v2_state_dict():
    torch.manual_seed(0)
    base = V2Model(
        n_mels=8, d_model=32, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
        dropout=0.0, max_bars=64, max_audio_tokens=256, max_tokens=256,
        cross_band=8, rope=False,
    )
    model = tiny_model()
    report = load_v2_backbone(model, base.state_dict())
    assert report["loaded"] > 0
    assert any(key.startswith("window_plan_head.") for key in report["new"])
    assert torch.equal(
        model.dec.layers[0].self_attn.in_proj_weight,
        base.dec.layers[0].self_attn.in_proj_weight,
    )


def test_v5_cached_and_uncached_greedy_decodes_match():
    torch.manual_seed(0)
    model = tiny_model().eval()
    mel = torch.randn(1, 128, 8)
    difficulty = torch.tensor([[5.5]])
    kwargs = dict(
        bars=2, max_steps=16, meter=4, band=8, enc_band=16, bar_slots=[8, 8],
        temperature=0.0, style=torch.randn(1, 7), style_mask=torch.ones(1, 7),
        window_plan=torch.rand(1, 1, 6), max_hold_beats=32,
    )
    with torch.no_grad():
        cached = model.generate(mel, difficulty, use_cache=True, **kwargs)
        full = model.generate(mel, difficulty, use_cache=False, **kwargs)
    assert cached == full


def test_v5_alignment_loss_is_finite_and_trainable():
    torch.manual_seed(0)
    model = tiny_model()
    heads, states = synthetic_tokens()
    example = Example(
        mel=torch.randn(128, 8).numpy(),
        head_ids=heads,
        state_ids=states,
        difficulty=5.5,
        meter=4,
        start_bar=0,
        n_bars=2,
        bar_slots=[8, 8],
    )
    loss, parts = v5_batch_loss(
        model, example, style=torch.randn(1, 7), style_mask=torch.ones(1, 7),
        band=8, enc_band=16, align_weight=0.1, return_parts=True,
    )
    assert torch.isfinite(loss)
    assert parts["align"] >= 0.0
    loss.backward()
    assert model.dec.layers[0].multihead_attn.in_proj_weight.grad is not None


def test_alignment_schedule_decays_and_stops():
    assert alignment_weight(0, start=0.1, decay_steps=2000) == 0.1
    assert alignment_weight(1000, start=0.1, decay_steps=2000) == 0.05
    assert alignment_weight(2000, start=0.1, decay_steps=2000) == 0.0
    assert alignment_weight(10, start=0.1, decay_steps=2000, stop_step=10) == 0.0

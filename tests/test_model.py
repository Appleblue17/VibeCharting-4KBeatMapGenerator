import pytest

torch = pytest.importorskip("torch")

from vc4k.model import VC4KModel, banded_causal_mask
from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE, HOLD_BODY, HOLD_HEAD, HOLD_TAIL, NONE, TAP


def tiny_model():
    return VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4, dropout=0.0)


def test_forward_shapes_and_backward():
    model = tiny_model()
    mel = torch.randn(2, 64, 80)
    head_in = torch.randint(0, model.head_vocab, (2, 12))
    head_in[:, 0] = HEAD_BAR
    state_in = torch.randint(0, 5, (2, 12, 4))
    difficulty = torch.rand(2, 1)

    struct_logits, pos_logits, state_logits = model(mel, head_in, state_in, difficulty)

    assert struct_logits.shape == (2, 12, 2)
    assert pos_logits.shape == (2, 12, model.max_pos)
    assert state_logits.shape == (2, 12, 4, 5)

    (struct_logits.sum() + pos_logits.sum() + state_logits.sum()).backward()
    assert any(p.grad is not None for p in model.parameters())


def test_encode_downsamples_by_conv_stride():
    model = tiny_model()
    mel = torch.randn(1, 32, 80)
    memory = model.encode(mel, torch.zeros(1, 1))
    assert memory.shape[1] == 8


def test_generate_starts_with_bar_and_respects_step_limit():
    model = tiny_model()
    mel = torch.randn(1, 32, 80)
    heads, states = model.generate(mel, torch.zeros(1, 1), bars=2, max_steps=5, meter=4)

    assert heads[0] == HEAD_BAR
    assert len(heads) <= 6
    assert len(states) == len(heads)


def test_banded_causal_mask_allows_band_and_summaries():
    head_in = torch.tensor(
        [[HEAD_BAR, HEAD_POS_BASE + 1, HEAD_POS_BASE + 2, HEAD_BAR, HEAD_POS_BASE + 3, HEAD_POS_BASE + 4]]
    )
    mask = banded_causal_mask(head_in, band=2)

    assert torch.isfinite(mask[0]).tolist() == [True, False, False, False, False, False]
    # last row: local {4,5} plus preceding BARs {0,3}
    assert torch.isfinite(mask[5]).tolist() == [True, False, False, True, True, True]


def test_forward_with_band_and_encoder_band():
    model = tiny_model()
    mel = torch.randn(1, 32, 80)
    head_in = torch.tensor([[HEAD_BAR, HEAD_POS_BASE + 1, HEAD_POS_BASE + 2, HEAD_BAR, HEAD_POS_BASE + 3]])
    state_in = torch.zeros(1, 5, 4, dtype=torch.long)

    struct_logits, pos_logits, state_logits = model(
        mel, head_in, state_in, torch.zeros(1, 1), band=2, enc_band=2
    )

    assert struct_logits.shape == (1, 5, 2)
    assert pos_logits.shape == (1, 5, model.max_pos)
    assert state_logits.shape == (1, 5, 4, 5)


def test_generate_with_band():
    model = tiny_model()
    mel = torch.randn(1, 32, 80)
    heads, states = model.generate(
        mel, torch.zeros(1, 1), bars=1, max_steps=4, meter=4, band=2, enc_band=2
    )
    assert heads[0] == HEAD_BAR
    assert len(states) == len(heads)


def test_generate_never_emits_an_empty_pos_row():
    model = tiny_model()
    mel = torch.randn(1, 32, 80)
    heads, states = model.generate(mel, torch.zeros(1, 1), bars=1, max_steps=8, meter=4)
    for head, row in zip(heads, states):
        if head >= HEAD_POS_BASE:
            assert any(row), (head, row)


def test_generate_respects_bars():
    model = tiny_model()
    mel = torch.randn(1, 200, 80)
    heads, _ = model.generate(
        mel, torch.zeros(1, 1), bars=3, max_steps=2000, meter=4, band=4, enc_band=8
    )
    assert heads.count(HEAD_BAR) == 4            # 3 content bars + the closing BAR


def test_convnext_stem_total_stride_and_shape():
    from vc4k.model import ConvStem

    stem = ConvStem(80, 16, strides=(1, 2, 2, 2))
    assert stem.total_stride == 8
    assert stem(torch.randn(1, 48 * 4, 80)).shape == (1, 48 * 4 // 8, 16)

    stem = ConvStem(80, 16, strides=(4, 2, 2))
    assert stem.total_stride == 16
    assert stem(torch.randn(1, 48 * 4, 80)).shape == (1, 48 * 4 // 16, 16)


def test_model_with_convnext_stem_adds_bar_summaries():
    model = VC4KModel(
        n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
        conv_stride=8, stem_strides=(1, 2, 2, 2), dropout=0.0,
    )
    assert model.conv_stride == 8
    mel = torch.randn(1, 384, 80)  # 2 bars of 4/4
    memory = model.encode(mel, torch.zeros(1, 1), enc_band=64, meter=4)
    assert memory.shape[1] == 384 // 8 + 2


def test_legacy_stem_is_still_available():
    model = VC4KModel(
        n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
        conv_stride=8, dropout=0.0,
    )
    assert model.conv_stride == 8
    assert "net.0.weight" in dict(model.stem.named_parameters())


def test_banded_attention_matches_full_attention_output():
    torch.manual_seed(0)
    model = tiny_model()
    model.eval()
    mel = torch.randn(1, 128, 80)
    head = torch.tensor(
        [[HEAD_BAR, HEAD_POS_BASE + 1, HEAD_POS_BASE + 2, HEAD_BAR, HEAD_POS_BASE + 3]]
    )
    state = torch.zeros(1, 5, 4, dtype=torch.long)
    difficulty = torch.zeros(1, 1)

    with torch.no_grad():
        full_s, full_p, _ = model(mel, head, state, difficulty, band=None, enc_band=None)
        banded_s, banded_p, _ = model(mel, head, state, difficulty, band=1000, enc_band=1000)

    assert torch.allclose(full_s, banded_s, atol=1e-5)
    assert torch.allclose(full_p, banded_p, atol=1e-5)


def test_cached_generate_matches_uncached():
    torch.manual_seed(0)
    model = tiny_model()
    model.eval()
    mel = torch.randn(1, 64, 80)
    difficulty = torch.zeros(1, 1)

    cached = model.generate(
        mel, difficulty, bars=2, max_steps=12, meter=4, band=4, enc_band=8, use_cache=True
    )
    uncached = model.generate(
        mel, difficulty, bars=2, max_steps=12, meter=4, band=4, enc_band=8, use_cache=False
    )

    assert cached[0] == uncached[0]
    assert cached[1] == uncached[1]


def test_cached_generate_matches_uncached_with_full_attention():
    torch.manual_seed(1)
    model = tiny_model()
    model.eval()
    mel = torch.randn(1, 64, 80)
    difficulty = torch.zeros(1, 1)

    cached = model.generate(mel, difficulty, bars=2, max_steps=10, meter=4, enc_band=8, use_cache=True)
    uncached = model.generate(mel, difficulty, bars=2, max_steps=10, meter=4, enc_band=8, use_cache=False)

    assert cached == uncached


def test_cached_generate_respects_an_encoder_only_difficulty():
    # Regression (ISS-22): the cached decoder builds its input tensor by hand, so it must mirror
    # forward()'s difficulty_in_decoder guard. Otherwise an encoder-only model is decoded with a
    # decoder-side bias it never trained on, which distorted free-running generation.
    torch.manual_seed(3)
    model = VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
                      conv_stride=4, dropout=0.0, difficulty_in_decoder=False)
    model.eval()
    mel = torch.randn(1, 64, 80)
    difficulty = torch.full((1, 1), 5.0)

    cached = model.generate(mel, difficulty, bars=2, max_steps=10, meter=4,
                            band=4, enc_band=8, use_cache=True)
    uncached = model.generate(mel, difficulty, bars=2, max_steps=10, meter=4,
                              band=4, enc_band=8, use_cache=False)

    assert cached[0] == uncached[0]
    assert cached[1] == uncached[1]


def test_encoder_adds_one_summary_token_per_bar():
    model = tiny_model()
    mel = torch.randn(1, 384, 80)  # 2 bars of 4/4; stride 4 -> 96 audio tokens
    memory = model.encode(mel, torch.zeros(1, 1), enc_band=64, meter=4)
    assert memory.shape[1] == 96 + 2


def test_encode_uses_per_bar_slots_for_meter_changes():
    model = tiny_model()
    # 4/4 then 3/4: 192 + 144 slots -> 84 audio tokens at stride 4, plus 2 summaries
    mel = torch.randn(1, 192 + 144, 80)
    memory = model.encode(
        mel, torch.zeros(1, 1), enc_band=64, meter=4, bar_slots=[192, 144]
    )
    assert memory.shape[1] == 84 + 2


def test_forward_with_encoder_summaries():
    model = tiny_model()
    mel = torch.randn(1, 384, 80)
    head_in = torch.tensor([[HEAD_BAR, HEAD_POS_BASE + 1, HEAD_BAR, HEAD_POS_BASE + 2]])
    state_in = torch.zeros(1, 4, 4, dtype=torch.long)
    struct_logits, pos_logits, _ = model(
        mel, head_in, state_in, torch.zeros(1, 1), band=8, enc_band=64, meter=4
    )
    assert struct_logits.shape == (1, 4, 2)
    assert pos_logits.shape == (1, 4, model.max_pos)


def test_single_head_mode_reconstructs_the_joint_exactly():
    model = VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
                      conv_stride=4, dropout=0.0, head_mode="single")
    assert "head_out.weight" in model.state_dict()
    assert "struct_out.weight" not in model.state_dict()
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        joint = model.head_out(x)
        struct, pos = model._head_logits(x)
    rebuilt = model.head_log_probs(struct[0], pos[0])
    assert torch.allclose(rebuilt, torch.log_softmax(joint[0], dim=-1), atol=1e-5)


def test_infer_time_counts_bars_and_marks_bar_rows():
    model = VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
                      conv_stride=4, dropout=0.0, time_embed=True)
    head = torch.tensor([[HEAD_BAR, HEAD_POS_BASE + 1, HEAD_POS_BASE + 2,
                         HEAD_BAR, HEAD_POS_BASE + 5]])
    bar, inbar = model._infer_time(head)
    assert bar.tolist() == [[0, 0, 0, 1, 1]]
    assert inbar[0, 0].item() == model.max_pos          # BAR rows use the reserved slot
    assert inbar[0, 1:3].tolist() == [1, 2]
    assert inbar[0, 3].item() == model.max_pos
    assert inbar[0, 4].item() == 5


def test_time_embed_adds_new_tables_only_when_enabled():
    off = VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
                    conv_stride=4, dropout=0.0)
    assert off.time_embed is False
    assert "dec_bar_pos.weight" not in off.state_dict()
    on = VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
                   conv_stride=4, dropout=0.0, time_embed=True)
    assert "dec_bar_pos.weight" in on.state_dict()
    assert on.dec_inbar_pos.num_embeddings == on.max_pos + 1


def test_forward_return_attn_shapes_match_memory():
    model = VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=2,
                      conv_stride=4, dropout=0.0)
    mel = torch.randn(1, 64, 80)
    head_in = torch.tensor([[HEAD_BAR, HEAD_POS_BASE + 1, HEAD_POS_BASE + 2, HEAD_BAR]])
    state_in = torch.zeros(1, 4, 4, dtype=torch.long)
    out = model(mel, head_in, state_in, torch.zeros(1, 1), band=8, enc_band=8,
                return_attn=True)
    assert len(out) == 4 and len(out[3]) == 2
    memory_len = model.encode(mel, torch.zeros(1, 1), enc_band=8).shape[1]
    for attn in out[3]:
        assert attn.shape == (1, 4, memory_len)
        assert torch.allclose(attn.sum(-1), torch.ones(1, 4), atol=1e-5)


def test_cached_and_uncached_decode_agree_with_time_embed():
    # The cached loop carries the musical coordinates forward while forward() infers them from the
    # whole prefix; if the two ever disagree, generation and training pick different positions.
    torch.manual_seed(0)
    model = VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
                      conv_stride=4, dropout=0.0, time_embed=True)
    model.eval()
    mel = torch.randn(1, 384, 80)
    cached = model.generate(mel, torch.zeros(1, 1), bars=2, meter=4, band=16, enc_band=64,
                            use_cache=True)
    uncached = model.generate(mel, torch.zeros(1, 1), bars=2, meter=4, band=16, enc_band=64,
                              use_cache=False)
    assert cached == uncached

def test_load_state_tolerates_a_missing_aux_head_but_not_other_keys():
    from vc4k.model import load_state
    kwargs = dict(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
                  conv_stride=4, dropout=0.0)
    donor = VC4KModel(**kwargs)
    state = {k: v for k, v in donor.state_dict().items() if not k.startswith("bar_count_out")}
    target = VC4KModel(**kwargs)
    load_state(target, state)                      # the training-only aux head may be absent
    broken = dict(state)
    broken.pop("head_emb.weight")
    with pytest.raises(RuntimeError):
        load_state(target, broken)


def test_head_log_probs_is_a_normalised_joint_distribution():
    model = tiny_model()
    struct = torch.zeros(1, 1, 2)
    struct[0, 0, 1] = 2.0                      # POS favoured structurally
    pos = torch.full((1, 1, model.max_pos), -10.0)
    pos[0, 0, 7] = 3.0
    logp = model.head_log_probs(struct, pos)
    assert logp.shape == (1, 1, model.head_vocab)
    assert float(torch.logsumexp(logp, dim=-1)) == pytest.approx(0.0, abs=1e-5)
    assert int(logp.argmax(-1)) == HEAD_POS_BASE + 7
    # Logit adjustment is applied per factor: pulling POS down by 50 nats flips the argmax to BAR,
    # which is what stops a balanced position objective from distorting the structural decision.
    adjusted = model.head_log_probs(struct, pos, struct_log=torch.tensor([0.0, 50.0]))
    assert int(adjusted.argmax(-1)) == HEAD_BAR

def test_encode_clips_bar_slots_instead_of_dropping_every_summary():
    # The crop is round(end*R) - round(start*R) frames, which can be one frame short of
    # sum(bar_slots); that used to fail the total <= frames guard and silently remove every
    # per-bar summary. The tail is clipped instead, so the summary survives.
    model = tiny_model()
    mel = torch.randn(1, 100, 80)
    frames = model.stem(mel).shape[1]
    bar_slots = [4 * frames + 8]          # one bar, two stem tokens more than the audio
    memory = model.encode(mel, torch.zeros(1, 1), enc_band=64, meter=4, bar_slots=bar_slots)
    assert memory.shape[1] == frames + 1  # audio frames plus the (clipped) bar summary


def test_encode_can_return_raw_bar_summaries_for_the_aux_loss():
    model = tiny_model()
    mel = torch.randn(1, 384, 80)  # 2 bars of 4/4 at stride 4
    memory, summaries = model.encode(
        mel, torch.zeros(1, 1), enc_band=64, meter=4, return_bar_summaries=True
    )
    assert memory.shape[1] == 96 + 2
    assert summaries.shape == (1, 2, 16)   # raw pooled audio, before bar_pos is added
    assert model.encode(mel, torch.zeros(1, 1), enc_band=64, meter=4).shape[1] == 98


def test_difficulty_in_decoder_flag_controls_the_decoder_bias():
    from vc4k.train import build_model
    on = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                     dropout=0.0, difficulty_in_decoder=True)
    off = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                      dropout=0.0, difficulty_in_decoder=False)
    assert on.difficulty_in_decoder is True and off.difficulty_in_decoder is False
    mel = torch.randn(1, 64, 80)
    head = torch.tensor([[HEAD_BAR, HEAD_POS_BASE + 1]])
    state = torch.zeros(1, 2, 4, dtype=torch.long)
    # With the flag off, changing the difficulty must not change the decoder's own bias term,
    # i.e. the two forwards differ only through cross-attention to the encoder memory.
    a_s, a_p, _ = off(mel, head, state, torch.zeros(1, 1))
    b_s, b_p, _ = off(mel, head, state, torch.full((1, 1), 5.0))
    # Still conditioned through the encoder even without the decoder-side bias term.
    assert not torch.allclose(a_s, b_s) or not torch.allclose(a_p, b_p)
    assert off.encode(mel, torch.zeros(1, 1)).shape == off.encode(mel, torch.full((1, 1), 5.0)).shape


def test_marginal_role_decode_differs_from_joint_when_the_position_head_is_flat():
    model = tiny_model()
    struct_logits = torch.log(torch.tensor([0.3, 0.7])).view(1, 1, 2)
    pos_logits = torch.zeros(1, 1, model.max_pos)          # uniform position head
    state_logits = torch.zeros(1, 1, 4, 5)
    struct_lp, pos_lp = model.head_factors(struct_logits, pos_logits)

    # Joint argmax asks "is BAR more likely than the single best POS_p?". With max_pos uniform
    # positions every P(POS_p) ~ 0.7/max_pos, far below P(BAR)=0.3, so it picks BAR even though
    # P(POS) = 0.7. That is the bias the marginal decode removes.
    joint = model.head_log_probs(struct_logits, pos_logits)
    assert int(joint.argmax(-1)) == HEAD_BAR

    # Marginalising the position out gives P(POS) = 0.7, so the role decision is POS.
    nxt, _ = model._pick_next_marginal(
        struct_lp[0, -1], pos_lp[0, -1], state_logits,
        max_pos=model.max_pos, temperature=0.0,
    )
    assert nxt >= HEAD_POS_BASE


def test_max_pos_for_bar_follows_the_bar_being_written():
    model = tiny_model()
    spans = [192, 336, 144]               # 4/4, 7/4, 3/4
    assert model._max_pos_for_bar(spans, 1, 192) == 192
    assert model._max_pos_for_bar(spans, 2, 192) == 336
    assert model._max_pos_for_bar(spans, 3, 192) == 144
    assert model._max_pos_for_bar(spans, 99, 192) == 144    # clamp past the last known bar
    assert model._max_pos_for_bar(None, 2, 192) == 192      # no bar_slots -> the caller default
    assert model._max_pos_for_bar([0, 192], 1, 192) == 0    # fully truncated -> no POS at all

def test_pick_next_masks_positions_beyond_the_bar_span():
    model = tiny_model()
    head = torch.full((1, 1, model.head_vocab), -10.0)
    head[0, -1, HEAD_POS_BASE + 200] = 100.0          # only legal past max_pos 200
    state = torch.zeros(1, 1, 4, 5)
    assert model._pick_next(head, state, max_pos=192)[0] == HEAD_BAR   # masked -> falls to BAR
    assert model._pick_next(head, state, max_pos=240)[0] == HEAD_POS_BASE + 200


def test_pick_next_forbids_positions_at_or_before_the_last_row():
    model = tiny_model()
    head = torch.full((1, 1, model.head_vocab), -10.0)
    head[0, -1, HEAD_BAR] = -5.0                      # BAR stays the best legal token
    head[0, -1, HEAD_POS_BASE + 4] = 100.0            # but this slot was already written
    state = torch.zeros(1, 1, 4, 5)
    assert model._pick_next(head, state, max_pos=192, last_pos=4)[0] == HEAD_BAR


def test_pick_next_forbids_illegal_key_states():
    model = tiny_model()
    head = torch.full((1, 1, model.head_vocab), -10.0)
    head[0, -1, HEAD_POS_BASE + 4] = 100.0
    state = torch.full((1, 1, 4, 5), -10.0)
    state[0, -1, 0, HOLD_HEAD] = 100.0        # column 0 wants to start a hold
    state[0, -1, 1, TAP] = 100.0              # column 1 wants a tap
    # Column 0 is already holding: a tap or a second head there would overlap the open hold.
    _, best = model._pick_next(head, state, max_pos=192, open_holds={0})
    assert best[0] != TAP and best[0] != HOLD_HEAD
    # Column 1 is not holding: a body/tail without a head is meaningless.
    _, best = model._pick_next(head, state, max_pos=192, open_holds={1})
    assert best[1] != HOLD_BODY and best[1] != HOLD_TAIL


def test_bar_gate_continues_the_bar_instead_of_closing_it_early():
    model = tiny_model()
    head = torch.full((1, 1, model.head_vocab), -10.0)
    head[0, -1, HEAD_BAR] = 100.0
    head[0, -1, HEAD_POS_BASE + 5] = 90.0
    state = torch.full((1, 1, 4, 5), -10.0)
    state[0, -1, :, TAP] = 10.0

    # Without the gate the model closes the bar; the gate masks only BAR, so the next row
    # continues the bar's natural rhythm at the best still-legal position (slot 5 here).
    assert model._pick_next(head, state, max_pos=20, bar_gate_pos=0)[0] == HEAD_BAR
    nxt, _ = model._pick_next(head, state, max_pos=20, bar_gate_pos=10)
    assert nxt == HEAD_POS_BASE + 5

    # When every other position is already used the gate cannot continue; BAR must still work.
    nxt, _ = model._pick_next(head, state, max_pos=20, bar_gate_pos=10,
                              used_positions=set(range(20)))
    assert nxt == HEAD_BAR

    # If the normal draw already chose an early POS row, the gate must not interfere: it only
    # replaces BAR, otherwise a dense bar would jump straight to the gate and lose its middle.
    open_head = torch.full((1, 1, model.head_vocab), -10.0)
    open_head[0, -1, HEAD_BAR] = -9.0
    open_head[0, -1, HEAD_POS_BASE + 5] = 10.0
    nxt, _ = model._pick_next(open_head, state, max_pos=20, bar_gate_pos=10)
    assert nxt == HEAD_POS_BASE + 5


def test_marginal_bar_gate_forces_pos_over_bar():
    model = tiny_model()
    struct = torch.tensor([[[20.0, 0.0]]])
    pos = torch.zeros(1, 1, 20)
    pos[0, -1, 5] = 10.0
    state = torch.full((1, 1, 4, 5), -10.0)
    state[0, -1, :, TAP] = 10.0

    nxt, _ = model._pick_next_marginal(
        struct[0, -1], pos[0, -1], state, max_pos=20, bar_gate_pos=10)
    assert nxt == HEAD_POS_BASE + 5

    # A POS role draw keeps its own early position; the gate only rescues an actual BAR.
    pos_role = torch.tensor([[[0.0, 10.0]]])
    nxt, _ = model._pick_next_marginal(
        pos_role[0, -1], pos[0, -1], state, max_pos=20, bar_gate_pos=10)
    assert nxt == HEAD_POS_BASE + 5


def test_generate_clamps_max_steps_to_the_position_table():
    from vc4k.train import build_model

    # max_tokens rows fit in dec_pos; a huge max_steps must not index past it.
    model = build_model(d_model=8, nhead=2, enc_layers=1, dec_layers=1, conv_stride=4,
                        dropout=0.0, max_tokens=12, max_audio_tokens=64, max_bars=16)
    heads, states = model.generate(torch.randn(1, 64, 80), torch.zeros(1, 1),
                                   bars=1000, max_steps=10 ** 6, meter=4)
    assert len(heads) <= 13
    assert len(states) == len(heads)


def test_slot_prefix_and_absolute_slot():
    model = tiny_model()
    prefix = model._slot_prefix([192, 192, 192], bars=3, meter=4)
    assert prefix == [0, 192, 384, 576]
    assert model._abs_slot(prefix, [192, 192, 192], 1, 10, 4) == 202
    assert model._slot_prefix(None, bars=3, meter=4) is None
    assert model._abs_slot(None, None, 2, 5, 4) == 2 * 192 + 5


def test_apply_hold_guard_forces_tail_only_past_the_limit():
    model = tiny_model()
    # 49 slots = just past 1 beat at R=48: the guard must fire and report it.
    best = [HOLD_BODY, NONE, NONE, NONE]
    report: list = []
    out = model._apply_hold_guard(best, {0: (0, 0, 0)}, 49, 0, 49, 1.0, report)
    assert out[0] == HOLD_TAIL
    assert len(report) == 1
    assert report[0]["column"] == 0 and report[0]["beats"] > 1.0
    # 48 slots = exactly the limit: still open.
    best = [HOLD_BODY, NONE, NONE, NONE]
    model._apply_hold_guard(best, {0: (0, 0, 0)}, 48, 0, 48, 1.0)
    assert best[0] == HOLD_BODY
    # Disabled guard leaves the hold alone.
    best = [HOLD_BODY, NONE, NONE, NONE]
    model._apply_hold_guard(best, {0: (0, 0, 0)}, 10 ** 9, 9, 9, None)
    assert best[0] == HOLD_BODY


def test_generate_hold_guard_closes_a_hold_that_never_ends():
    model = tiny_model()

    def fake_pick_next_marginal(struct_lp, pos_lp, state_logits, max_pos,
                                used_positions=None, last_pos=-1, open_holds=(),
                                temperature=0.0, top_k=0, generator=None, state_log=None):
        # Script a hold head on the first row and no tail after it; every row advances by one slot.
        row = [HOLD_HEAD if last_pos < 0 else NONE, NONE, NONE, NONE]
        return HEAD_POS_BASE + last_pos + 1, row

    model._pick_next_marginal = fake_pick_next_marginal
    mel = torch.randn(1, 192, 80)
    for use_cache in (True, False):
        report: list = []
        heads, states = model.generate(
            mel, torch.zeros(1, 1), bars=1, meter=4, max_steps=60,
            use_cache=use_cache, max_hold_beats=1.0, guard_report=report,
        )
        tails = [index for index, row in enumerate(states) if row[0] == HOLD_TAIL]
        assert tails, "the guard never closed the open hold (use_cache={})".format(use_cache)
        assert report and report[0]["column"] == 0
        # 48 slots after the head = 1 beat; the first tail must be at or just past that.
        head_index = next(i for i, row in enumerate(states) if row[0] == HOLD_HEAD)
        assert tails[0] - head_index >= 48

def tiny_joint_model():
    return VC4KModel(n_mels=80, d_model=16, nhead=2, enc_layers=1, dec_layers=1,
                     conv_stride=4, dropout=0.0, state_head="joint")


def test_joint_state_head_forward_shape_and_backward():
    from vc4k.model import STATE_JOINT
    model = tiny_joint_model()
    mel = torch.randn(2, 32, 80)
    head_in = torch.randint(0, model.head_vocab, (2, 6))
    head_in[:, 0] = HEAD_BAR
    state_in = torch.randint(0, 5, (2, 6, 4))
    _, _, state = model(mel, head_in, state_in, torch.rand(2, 1))
    assert state.shape == (2, 6, STATE_JOINT)
    state.sum().backward()
    assert model.state_joint_out.weight.grad is not None


def test_joint_head_product_init_reproduces_the_independent_head():
    from vc4k.model import init_joint_head_from_independent
    independent = tiny_model()
    joint = tiny_joint_model()
    init_joint_head_from_independent(joint, {
        "state_out.weight": independent.state_out.weight.detach().clone(),
        "state_out.bias": independent.state_out.bias.detach().clone(),
    })
    x = torch.randn(3, 4, 16)
    with torch.no_grad():
        p_ind = torch.softmax(independent._state_logits(x), dim=-1)     # [3,4,4,5]
        joint_logits = joint._state_logits(x)
        p_joint = torch.softmax(joint_logits, dim=-1).view(3, 4, 5, 5, 5, 5)
        marginals = torch.softmax(joint.state_marginal_logits(joint_logits), dim=-1)
    product = (p_ind[..., 0, :, None, None, None] * p_ind[..., 1, None, :, None, None]
               * p_ind[..., 2, None, None, :, None] * p_ind[..., 3, None, None, None, :])
    assert torch.allclose(p_joint, product, atol=1e-5)
    assert torch.allclose(marginals, p_ind, atol=1e-5)


def test_joint_legal_mask_matches_hold_transitions():
    from vc4k.model import STATE_JOINT, joint_state_tuple
    legal = VC4KModel._joint_legal({0}, torch.device("cpu"))
    assert legal.shape == (STATE_JOINT,)
    assert not bool(legal[0])                      # a POS row may not be all-NONE
    assert int(legal.sum()) == 2 * 3 ** 3          # column 0 continues, the other three start
    for index in range(STATE_JOINT):
        states = joint_state_tuple(index)
        expected = all(
            (value in (HOLD_BODY, HOLD_TAIL)) if column == 0
            else (value in (NONE, TAP, HOLD_HEAD))
            for column, value in enumerate(states)
        )
        assert bool(legal[index]) == expected


def test_joint_pick_states_respects_holds_and_never_empty():
    model = tiny_joint_model()
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(1, 1, 625)
    for open_holds in ([], [0], [1, 2], [0, 1, 2, 3]):
        for _ in range(50):
            states = model._pick_states_joint(logits, set(open_holds), True, 1.0, 0, generator)
            assert any(states), "a POS row must carry at least one note"
            for column, value in enumerate(states):
                if column in open_holds:
                    assert value in (HOLD_BODY, HOLD_TAIL)
                else:
                    assert value in (NONE, TAP, HOLD_HEAD)


def test_joint_generate_cached_matches_uncached():
    model = tiny_joint_model()
    mel = torch.randn(1, 32, 80)
    cached = model.generate(mel, torch.zeros(1, 1), bars=3, meter=4,
                            temperature=1.0, seed=0, use_cache=True)
    plain = model.generate(mel, torch.zeros(1, 1), bars=3, meter=4,
                           temperature=1.0, seed=0, use_cache=False)
    assert cached == plain
    for head, row in zip(*cached):
        if head >= HEAD_POS_BASE:
            assert any(row)


def test_load_state_allows_a_state_head_swap_only_when_asked():
    from vc4k.model import load_state
    independent = tiny_model()
    joint = tiny_joint_model()
    with pytest.raises(RuntimeError):
        load_state(joint, independent.state_dict())
    load_state(joint, independent.state_dict(), allow_state_head=True)




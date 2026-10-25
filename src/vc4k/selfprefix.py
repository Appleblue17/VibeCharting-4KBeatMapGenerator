"""Self-prefix (DAgger) example construction and masked loss.

The model-generated prefix is cut at a BAR boundary and the human continuation is appended after
that BAR, so the decoder is trained on the distribution it actually visits at inference time.
The logic lives here (not in the sbatch script) so the cut arithmetic and the loss masking are
unit-tested; the cluster script only owns the training loop.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import joint_state_index_tensor
from .tokenizer import COLUMNS, HEAD_BAR, HEAD_POS_BASE

MIN_CONTINUATION = 16  # tokens; shorter tails do not carry a useful continuation objective


def self_pair(example, generated, cut_fraction: float):
    """Cut the generated stream at a BAR, append the human continuation after that BAR.

    Returns (heads, states, prefix_len) or None when the pair cannot be built. The cut is the
    round(bars * cut_fraction)-th BAR (0 is the opening BAR, so a cut of 0 would train only the
    continuation of bar 0 with no self-prefix at all; cuts are clamped to [1, bars - 1]).
    """
    if not 0.0 < cut_fraction < 1.0:
        raise ValueError("cut_fraction must be in (0, 1)")
    heads_g = generated["heads"].astype(np.int64)
    states_g = generated["states"].astype(np.int64)
    gold_h = np.asarray(example.head_ids, dtype=np.int64)
    gold_s = np.asarray(example.state_ids, dtype=np.int64)
    bars = int(generated["bars"])
    if bars < 2:
        return None
    cut = max(1, min(bars - 1, int(round(bars * cut_fraction))))
    gen_bars = np.flatnonzero(heads_g == HEAD_BAR)
    gold_bars = np.flatnonzero(gold_h == HEAD_BAR)
    if cut >= len(gen_bars) or cut >= len(gold_bars):
        return None
    prefix_end = int(gen_bars[cut]) + 1
    gold_start = int(gold_bars[cut]) + 1
    if len(gold_h) - gold_start < MIN_CONTINUATION:
        return None
    combined_h = np.concatenate([heads_g[:prefix_end], gold_h[gold_start:]])
    combined_s = np.concatenate([states_g[:prefix_end], gold_s[gold_start:]])
    return combined_h, combined_s, prefix_end


def self_prefix_loss(model, example, combined_h, combined_s, prefix_len, device,
                     band=None, enc_band=None):
    """Cross-entropy on the human continuation, with the self-prefix frozen out of the loss.

    keep[i] selects the label that predicts combined[i + 1]; the first such label is at
    prefix_len - 1 (the model input on the cut BAR predicts the first human row after it).
    """
    mel_t = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
    diff_t = torch.tensor([[example.difficulty]], dtype=torch.float32, device=device)
    with torch.no_grad():
        memory = model.encode(mel_t, diff_t, enc_band=enc_band, meter=example.meter,
                              bar_slots=example.bar_slots)
        plan = model.predict_plan(memory, example.bar_slots) if model.plan_window_bars > 0 else None
    head_in = torch.tensor(combined_h[:-1][None], dtype=torch.long, device=device)
    state_in = torch.tensor(combined_s[:-1][None], dtype=torch.long, device=device)
    struct_logits, pos_logits, state_logits = model(
        mel_t, head_in, state_in, diff_t, memory=memory, band=band, meter=example.meter,
        bar_slots=example.bar_slots, plan=plan)
    struct_logits = struct_logits[0]
    pos_logits = pos_logits[0]
    state_logits = state_logits[0]
    labels_h = torch.tensor(combined_h[1:], dtype=torch.long, device=device)
    labels_s = torch.tensor(combined_s[1:], dtype=torch.long, device=device)
    keep = torch.arange(labels_h.numel(), device=device) >= (prefix_len - 1)
    if not bool(keep.any()):
        raise ValueError("prefix_len leaves no continuation label")
    is_pos = labels_h >= HEAD_POS_BASE
    struct_loss = F.cross_entropy(struct_logits[keep], is_pos[keep].long())
    pos_rows = keep & is_pos
    if not bool(pos_rows.any()):
        return struct_loss
    pos_loss = F.cross_entropy(pos_logits[pos_rows], labels_h[pos_rows] - HEAD_POS_BASE)
    # The joint CE sums the four columns, so divide by COLUMNS to keep the same scale as the
    # independent head. (Dividing by the sequence length, as an earlier draft did, made this term
    # T/4 times too small and left the state head effectively untrained on self-prefix pairs.)
    state_loss = F.cross_entropy(
        state_logits[pos_rows], joint_state_index_tensor(labels_s[pos_rows])
    ) / COLUMNS
    return struct_loss + pos_loss + state_loss

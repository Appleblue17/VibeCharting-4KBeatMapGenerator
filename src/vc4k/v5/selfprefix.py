"""v5 self-prefix (DAgger) loss with style and window-plan conditioning."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..model import joint_state_index_tensor
from ..tokenizer import COLUMNS, HEAD_BAR, HEAD_POS_BASE


def v5_self_prefix_loss(model, example, combined_h, combined_s, prefix_len, device,
                        band=None, enc_band=None, style=None, style_mask=None,
                        plan_gain: float = 1.0, return_nll: bool = False):
    """Cross-entropy on the continuation after a model-generated prefix.

    The prefix is frozen out of the loss: keep[i] selects the label predicting
    combined[i + 1], so the first continuation label is at prefix_len - 1. The decoder
    is conditioned on the same predicted window plan and style that generation uses.
    """
    combined_h = np.asarray(combined_h, dtype=np.int64)
    combined_s = np.asarray(combined_s, dtype=np.int64)
    mel_t = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
    diff_t = torch.tensor([[example.difficulty]], dtype=torch.float32, device=device)
    with torch.no_grad():
        memory = model.encode(
            mel_t, diff_t, enc_band=enc_band, meter=example.meter,
            bar_slots=example.bar_slots,
        )
        plan = model.predict_window_plan(memory, example.bar_slots)
    head_in = torch.tensor(combined_h[:-1][None], dtype=torch.long, device=device)
    state_in = torch.tensor(combined_s[:-1][None], dtype=torch.long, device=device)
    outputs = model(
        mel_t, head_in, state_in, diff_t, memory=memory, band=band,
        meter=example.meter, bar_slots=example.bar_slots, style=style,
        style_mask=style_mask, window_plan=plan, plan_gain=plan_gain,
    )
    struct_logits, pos_logits, state_logits = outputs
    labels_h = torch.tensor(combined_h[1:], dtype=torch.long, device=device)
    labels_s = torch.tensor(combined_s[1:], dtype=torch.long, device=device)
    keep = torch.arange(labels_h.numel(), device=device) >= (prefix_len - 1)
    if not bool(keep.any()):
        raise ValueError("prefix_len leaves no continuation label")

    is_pos = labels_h >= HEAD_POS_BASE
    struct_sum = F.cross_entropy(
        struct_logits[0][keep], is_pos[keep].long(), reduction="sum",
    )
    struct_loss = struct_sum / keep.sum().clamp_min(1)
    pos_rows = keep & is_pos
    if not bool(pos_rows.any()):
        nll = struct_loss
        return (struct_loss, nll) if return_nll else struct_loss
    pos_sum = F.cross_entropy(
        pos_logits[0][pos_rows], labels_h[pos_rows] - HEAD_POS_BASE, reduction="sum",
    )
    pos_loss = pos_sum / pos_rows.sum().clamp_min(1)
    state_sum = F.cross_entropy(
        state_logits[0][pos_rows], joint_state_index_tensor(labels_s[pos_rows]),
        reduction="sum",
    ) / COLUMNS
    state_loss = state_sum / pos_rows.sum().clamp_min(1)
    nll = (struct_sum + pos_sum + state_sum) / keep.sum().clamp_min(1)
    total = struct_loss + pos_loss + state_loss
    return (total, nll) if return_nll else total

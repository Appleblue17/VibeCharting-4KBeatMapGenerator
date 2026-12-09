"""Training loss for v5: chart CE + window-plan supervision."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..model import STATE_CLASSES, joint_class_weight, joint_state_index_tensor
from ..tokenizer import HEAD_POS_BASE
from ..train import alignment_index, example_to_tensors
from .features import window_features


def v5_batch_loss(model, example, *, style=None, style_mask=None, window_plan=None,
                  plan_weight: float = 1.0, plan_teacher_prob: float = 1.0,
                  plan_dropout: float = 0.0, plan_gain: float = 1.0,
                  plan_channel_gain=None, device: str = "cpu", band=None, enc_band=None,
                  struct_weight=None, pos_weight=None, state_weight=None,
                  align_weight: float = 0.0, align_sigma: float = 1.5,
                  generator=None, return_parts: bool = False):
    """One teacher-forced v5 step.

    ``window_plan`` is [1, W, C] or a list of per-window targets. When omitted it is computed
    from the example's token stream with :func:`window_features`. The decoder sees the teacher
    plan for ``plan_teacher_prob`` of steps and the detached predicted plan otherwise.
    """
    mel, difficulty, heads, states = example_to_tensors(example, device)
    if window_plan is None:
        window_plan = window_features(heads.tolist(), states.tolist(), model.window_bars)
    if isinstance(window_plan, torch.Tensor):
        empty = window_plan.numel() == 0
    else:
        empty = not window_plan
    if empty:
        raise ValueError("v5 needs at least one window target")
    if not isinstance(window_plan, torch.Tensor):
        window_plan = torch.tensor(window_plan, dtype=torch.float32, device=device)
    if window_plan.ndim == 2:
        window_plan = window_plan.unsqueeze(0)
    if window_plan.ndim != 3 or window_plan.shape[-1] != model.window_channels:
        raise ValueError(
            f"window_plan must be [B, W, {model.window_channels}], got {tuple(window_plan.shape)}"
        )

    memory = model.encode(
        mel, difficulty, enc_band=enc_band, meter=example.meter,
        bar_slots=example.bar_slots,
    )
    plan_hat = model.predict_window_plan(
        memory, example.bar_slots, n_windows=window_plan.shape[1],
    )
    head_target = heads[1:]
    if align_weight > 0.0:
        target = alignment_index(
            example, head_target, model.conv_stride, memory.shape[1], device,
        )
        align_center, align_valid = (
            (target[0].unsqueeze(0), target[1].unsqueeze(0)) if target is not None
            else (None, None)
        )
    else:
        align_center = align_valid = None
    count = min(plan_hat.shape[1], window_plan.shape[1])
    plan_loss = F.huber_loss(plan_hat[:, :count], window_plan[:, :count], delta=1.0)
    if generator is not None and float(torch.rand(1, generator=generator)) < plan_teacher_prob:
        plan_for_decoder = window_plan
    else:
        plan_for_decoder = plan_hat.detach()
    if plan_dropout and generator is not None:
        if float(torch.rand(1, generator=generator)) < plan_dropout:
            plan_for_decoder = torch.zeros_like(plan_for_decoder)

    outputs = model(
        mel, heads[:-1][None], states[:-1][None], difficulty, memory=memory, band=band,
        meter=example.meter, bar_slots=example.bar_slots, style=style, style_mask=style_mask,
        window_plan=plan_for_decoder, plan_gain=plan_gain,
        plan_channel_gain=plan_channel_gain,
        align_center=align_center, align_valid=align_valid, align_sigma=align_sigma,
        return_align=align_weight > 0.0,
    )
    if align_weight > 0.0:
        struct_logits, pos_logits, state_logits, align_loss = outputs
    else:
        struct_logits, pos_logits, state_logits = outputs
        align_loss = torch.zeros((), device=device)
    struct_logits = struct_logits[0]
    pos_logits = pos_logits[0]
    state_logits = state_logits[0]
    state_target = states[1:]
    is_pos = head_target >= HEAD_POS_BASE

    struct_loss = F.cross_entropy(struct_logits, is_pos.long(), weight=struct_weight)
    if bool(is_pos.any()):
        pos_loss = F.cross_entropy(
            pos_logits[is_pos], head_target[is_pos] - HEAD_POS_BASE, weight=pos_weight,
        )
    else:
        pos_loss = torch.zeros((), device=device)
    head_loss = struct_loss + pos_loss

    if bool(is_pos.any()):
        if model.state_head == "joint":
            weight = joint_class_weight(state_weight) if state_weight is not None else None
            state_loss = F.cross_entropy(
                state_logits[is_pos],
                joint_state_index_tensor(state_target[is_pos]),
                weight=weight,
            ) / state_target.shape[-1]
        else:
            state_loss = F.cross_entropy(
                state_logits[is_pos].reshape(-1, STATE_CLASSES),
                state_target[is_pos].reshape(-1),
                weight=state_weight,
            )
    else:
        state_loss = torch.zeros((), device=device)

    total = head_loss + state_loss + plan_weight * plan_loss + align_weight * align_loss
    if return_parts:
        parts = {
            "plan": float(plan_loss.detach()),
            "windows": int(count),
            "head": float(head_loss.detach()),
            "state": float(state_loss.detach()),
            "align": float(align_loss.detach()),
        }
        return total, parts
    return total

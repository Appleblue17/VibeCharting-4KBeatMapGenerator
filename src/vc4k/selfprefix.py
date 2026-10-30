"""Self-prefix (DAgger) example construction and masked loss.

The model-generated prefix is cut at a BAR boundary and the human continuation is appended after
that BAR, so the decoder is trained on the distribution it actually visits at inference time.
The logic lives here (not in the sbatch script) so the cut arithmetic and the loss masking are
unit-tested; the cluster script only owns the training loop.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .model import joint_state_index_tensor
from .tokenizer import COLUMNS, HEAD_BAR, HEAD_POS_BASE, NONE, R

MIN_CONTINUATION = 16  # tokens; shorter tails do not carry a useful continuation objective


@dataclass(frozen=True)
class RowRecord:
    """One POS row and its token index in the stream."""

    token_index: int
    slot: int
    bar: int
    columns: tuple[int, ...]


def _bar_offsets(bar_slots: list[int] | None, meter: int) -> list[int]:
    offsets = [0]
    if bar_slots:
        for span in bar_slots:
            offsets.append(offsets[-1] + int(span))
    return offsets


def token_slots(heads, bar_slots: list[int] | None = None, meter: int = 4) -> list[int]:
    """Absolute 1/48-beat slot for every token (BAR tokens sit at their bar start)."""
    offsets = _bar_offsets(bar_slots, meter)
    slots: list[int] = []
    bar = -1
    for head in heads:
        if int(head) == HEAD_BAR:
            bar += 1
            if bar_slots and bar < len(offsets) - 1:
                slot = offsets[bar]
            else:
                slot = bar * R * meter
        else:
            position = int(head) - HEAD_POS_BASE
            if bar < 0:
                slot = position
            elif bar_slots:
                base = offsets[min(bar, len(offsets) - 1)]
                width = (offsets[bar + 1] - offsets[bar]) if bar + 1 < len(offsets) else R * meter
                slot = base + min(position, max(width - 1, 0))
            else:
                slot = bar * R * meter + position
        slots.append(slot)
    return slots


def row_records(heads, states, bar_slots: list[int] | None = None,
                meter: int = 4) -> list[RowRecord]:
    """POS rows with their token index, slot, bar and column set."""
    slots = token_slots(heads, bar_slots, meter)
    records: list[RowRecord] = []
    bar = -1
    for index, head in enumerate(heads):
        if int(head) == HEAD_BAR:
            bar += 1
            continue
        columns = tuple(
            column for column, value in enumerate(states[index]) if int(value) != NONE)
        if not columns:
            continue
        records.append(RowRecord(index, slots[index], max(bar, 0), columns))
    return records


def self_pair(
    example,
    generated,
    cut_fraction: float | None = None,
    *,
    cut: int | None = None,
    continuation: str = "human",
):
    """Cut the generated stream at a BAR and append a continuation after that BAR.

    ``cut_fraction`` is the legacy interface.  ``cut`` is a BAR-token index (1..bars-1): generated
    bars 0..cut-1 are kept, and the continuation starts at content bar ``cut``.  ``continuation``
    selects the human rows (the DAgger positive) or the generated rows (the loop negative used by
    the contrastive repetition loss).
    """
    if continuation not in ("human", "generated"):
        raise ValueError("continuation must be 'human' or 'generated'")
    if cut is None:
        if cut_fraction is None:
            raise ValueError("cut or cut_fraction is required")
        if not 0.0 < cut_fraction < 1.0:
            raise ValueError("cut_fraction must be in (0, 1)")
        bars = int(generated["bars"])
        if bars < 2:
            return None
        cut = max(1, min(bars - 1, int(round(bars * cut_fraction))))
    else:
        if cut_fraction is not None:
            raise ValueError("pass cut or cut_fraction, not both")

    heads_g = generated["heads"].astype(np.int64)
    states_g = generated["states"].astype(np.int64)
    gold_h = np.asarray(example.head_ids, dtype=np.int64)
    gold_s = np.asarray(example.state_ids, dtype=np.int64)
    bars = int(generated["bars"])
    if not 1 <= int(cut) < bars:
        return None
    cut = int(cut)
    gen_bars = np.flatnonzero(heads_g == HEAD_BAR)
    if cut >= len(gen_bars):
        return None
    prefix_end = int(gen_bars[cut]) + 1

    if continuation == "human":
        source_h, source_s = gold_h, gold_s
        source_bars = np.flatnonzero(gold_h == HEAD_BAR)
    else:
        source_h, source_s = heads_g, states_g
        source_bars = gen_bars
    if cut >= len(source_bars):
        return None
    source_start = int(source_bars[cut]) + 1
    if len(source_h) - source_start < MIN_CONTINUATION:
        return None
    combined_h = np.concatenate([heads_g[:prefix_end], source_h[source_start:]])
    combined_s = np.concatenate([states_g[:prefix_end], source_s[source_start:]])
    return combined_h, combined_s, prefix_end


def self_pair_row(
    example,
    generated,
    cut_index: int,
    *,
    continuation: str = "human",
):
    """Cut the generated stream *after a row token* instead of at a bar boundary.

    The human continuation starts at the first human token whose musical slot is greater than the
    cut row's slot. That is what makes a cut inside a repeated run possible: the prefix can end
    after 2-6 repeated rows, and the target is the human row that breaks the stutter.
    """
    if continuation not in ("human", "generated"):
        raise ValueError("continuation must be 'human' or 'generated'")
    heads_g = np.asarray(generated["heads"], dtype=np.int64)
    states_g = np.asarray(generated["states"], dtype=np.int64)
    if not 0 <= int(cut_index) < len(heads_g):
        return None
    cut_index = int(cut_index)
    if int(heads_g[cut_index]) == HEAD_BAR:
        return None
    prefix_end = cut_index + 1
    gen_slots = token_slots(heads_g, example.bar_slots, example.meter)
    cut_slot = gen_slots[cut_index]

    gold_h = np.asarray(example.head_ids, dtype=np.int64)
    gold_s = np.asarray(example.state_ids, dtype=np.int64)
    if continuation == "human":
        source_h, source_s = gold_h, gold_s
        human_slots = token_slots(source_h, example.bar_slots, example.meter)
        source_start = next(
            (index for index, slot in enumerate(human_slots) if slot > cut_slot), None)
        if source_start is None:
            return None
    else:
        source_h, source_s = heads_g, states_g
        source_start = prefix_end
    if len(source_h) - source_start < MIN_CONTINUATION:
        return None
    combined_h = np.concatenate([heads_g[:prefix_end], source_h[source_start:]])
    combined_s = np.concatenate([states_g[:prefix_end], source_s[source_start:]])
    return combined_h, combined_s, prefix_end


def _forward_self_prefix(model, example, combined_h, combined_s, prefix_len, device,
                         band=None, enc_band=None, plan_gain: float = 1.0,
                         plan_channel_gain=None):
    """Forward one prefix+continuation and return logits, labels, mask and plan."""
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
        bar_slots=example.bar_slots, plan=plan, plan_gain=plan_gain,
        plan_channel_gain=plan_channel_gain)
    labels_h = torch.tensor(combined_h[1:], dtype=torch.long, device=device)
    labels_s = torch.tensor(combined_s[1:], dtype=torch.long, device=device)
    keep = torch.arange(labels_h.numel(), device=device) >= (prefix_len - 1)
    if not bool(keep.any()):
        raise ValueError("prefix_len leaves no continuation label")
    return (struct_logits[0], pos_logits[0], state_logits[0], labels_h, labels_s, keep, plan)


def self_prefix_loss(model, example, combined_h, combined_s, prefix_len, device,
                     band=None, enc_band=None, match_weight: float = 0.0,
                     return_nll: bool = False, plan_gain: float = 1.0,
                     plan_channel_gain=None):
    """Cross-entropy on the continuation, with the self-prefix frozen out of the loss.

    keep[i] selects the label that predicts combined[i + 1]; the first such label is at
    prefix_len - 1 (the model input on the cut BAR predicts the first row after it).  match_weight
    adds moment matching of the realised rows/events against the plan the decoder was conditioned
    on; CE alone constrains tokens, not the aggregate density.

    With return_nll=True the function also returns a length-normalised continuation NLL.  It is
    used by the contrastive repetition loss to compare the human and generated continuations.
    """
    (struct_logits, pos_logits, state_logits,
     labels_h, labels_s, keep, plan) = _forward_self_prefix(
        model, example, combined_h, combined_s, prefix_len, device, band, enc_band,
        plan_gain=plan_gain, plan_channel_gain=plan_channel_gain)
    is_pos = labels_h >= HEAD_POS_BASE
    struct_sum = F.cross_entropy(struct_logits[keep], is_pos[keep].long(), reduction="sum")
    struct_loss = struct_sum / keep.sum().clamp_min(1)
    pos_rows = keep & is_pos
    if not bool(pos_rows.any()):
        nll = struct_loss
        total = struct_loss
        return (total, nll) if return_nll else total
    pos_sum = F.cross_entropy(pos_logits[pos_rows], labels_h[pos_rows] - HEAD_POS_BASE,
                              reduction="sum")
    pos_loss = pos_sum / pos_rows.sum().clamp_min(1)
    # The joint CE sums the four columns, so divide by COLUMNS to keep the same scale as the
    # independent head. (Dividing by the sequence length, as an earlier draft did, made this term
    # T/4 times too small and left the state head effectively untrained on self-prefix pairs.)
    state_sum = F.cross_entropy(
        state_logits[pos_rows], joint_state_index_tensor(labels_s[pos_rows]), reduction="sum"
    ) / COLUMNS
    state_loss = state_sum / pos_rows.sum().clamp_min(1)
    nll = (struct_sum + pos_sum + state_sum) / keep.sum().clamp_min(1)

    match_loss = torch.zeros((), device=device)
    if match_weight and plan is not None and model.plan_window_bars > 0:
        from .train import plan_match_loss
        # Match the plan actually fed to the decoder (not the gold profile): the decoder should
        # realise its conditioning signal. The head is trained separately by the plan losses in the
        # teacher-forced half, so detaching the target avoids co-adapting the target to the decoder.
        # Only continuation rows count: the prefix is a fixed generated input, not a target. Windows
        # that contain any prefix row are dropped rather than compared with the full-window plan.
        width = model.plan_window_bars
        windows = plan.shape[1]
        bar = (torch.cumsum((labels_h == HEAD_BAR).long(), dim=0) - 1).clamp_min(0)
        window = (bar // width).clamp(max=windows - 1)
        window_valid = torch.ones(windows, dtype=torch.bool, device=device)
        for index in range(windows):
            selected = window == index
            if not bool(selected.any()) or not bool(keep[selected].all()):
                window_valid[index] = False
        match_plan = plan[0].detach()
        if plan_channel_gain is not None:
            gain = torch.as_tensor(
                plan_channel_gain, dtype=match_plan.dtype, device=match_plan.device)
            match_plan = match_plan * gain.view(1, -1)
        match_loss = plan_match_loss(
            model, struct_logits, state_logits, labels_h,
            (match_plan * plan_gain).cpu().tolist(), example.n_bars, device,
            mask=keep, window_valid=window_valid)
    total = struct_loss + pos_loss + state_loss + match_weight * match_loss
    return (total, nll) if return_nll else total


def contrastive_repetition_loss(positive_nll: torch.Tensor, negative_nll: torch.Tensor,
                                margin: float = 1.0) -> torch.Tensor:
    """Rank the human continuation above a repeated/loop continuation.

    Lower NLL is better.  The loss is zero once the human tail is better by ``margin``.
    """
    if margin < 0:
        raise ValueError("margin must be >= 0")
    return torch.relu(margin + positive_nll - negative_nll)


def choose_repeat_cut(rng, pools, weights, fallback):
    """Pick a loop cut, redistributing the weight of empty categories.

    ``pools`` holds ``inside``/``before``/``after`` cut lists; ``weights`` is
    ``(inside, before, after, random)`` and ``random`` draws from ``fallback`` (the full cut
    pool).  The old sampler fell through to a random cut when the preferred category was empty,
    which silently turned a missing inside pool into another random example.  Normalising over
    the categories that actually have cuts keeps the requested mix.
    """
    if len(weights) != 4:
        raise ValueError("weights must have four entries")
    categories = (
        ("inside", pools.get("inside", []), float(weights[0])),
        ("before", pools.get("before", []), float(weights[1])),
        ("after", pools.get("after", []), float(weights[2])),
        ("random", fallback, float(weights[3])),
    )
    available = [(cuts, weight) for _, cuts, weight in categories if cuts and weight > 0.0]
    if not available:
        return rng.choice(fallback)
    total = sum(weight for _, weight in available)
    draw = rng.random() * total
    for cuts, weight in available:
        if draw < weight:
            return rng.choice(cuts)
        draw -= weight
    return rng.choice(available[-1][0])

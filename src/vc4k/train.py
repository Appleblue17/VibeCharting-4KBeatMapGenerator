"""Training utilities for the Stage 1 model.

The Stage 1 gate is an **overfit-one-song** smoke test: a tiny model must be able to memorise one
chart's token stream. If it cannot, the schema or the model plumbing is wrong, and it is far
cheaper to find that here than on the server.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .dataset import PLAN_CELLS_SCALE, PLAN_ROWS_SCALE, Example
from .model import STATE_CLASSES, VC4KModel, joint_state_index_tensor, joint_class_weight
from .tokenizer import HEAD_BAR, HEAD_POS_BASE, HOLD_HEAD, HOLD_TAIL, NONE, R, TAP


def resolve_device(value: str = "auto") -> str:
    """Turn "auto" into cuda when it is available; otherwise pass the value through."""
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


def example_to_tensors(example: Example, device: str = "cpu"):
    mel = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
    difficulty = torch.tensor([[example.difficulty]], dtype=torch.float32, device=device)
    heads = torch.tensor(example.head_ids, dtype=torch.long, device=device)
    states = torch.tensor(example.state_ids, dtype=torch.long, device=device)
    return mel, difficulty, heads, states


def class_weights(
    counts: torch.Tensor, power: float = 0.5, max_weight: float = 10.0
) -> torch.Tensor:
    """Relative inverse-frequency class weights for an imbalanced cross-entropy.

    The most common class there is a target for keeps weight 1.0 and rarer classes are up-weighted by
    (max_count / count) ** power, clipped at max_weight. Anchoring on the majority (instead of
    normalising the weights to mean 1) keeps the loss scale stable and stops a rare class from
    silencing the majority. Unseen classes keep weight 1; they are never targets anyway.
    """
    counts = counts.float()
    weights = torch.ones_like(counts)
    observed = counts > 0
    if bool(observed.any()):
        reference = counts[observed].max()
        weights[observed] = (reference / counts[observed]).pow(power)
    return weights.clamp(max=max_weight)


def alignment_index(example: Example, head_target: torch.Tensor, conv_stride: int,
                    audio_len: int, device: str):
    """Per-row target audio token for the supervised cross-attention loss (ISSUE-RECORD ISS-27).

    head_target[t] is the token the output row t predicts (heads[t + 1]). Its bar index is the
    running count of BAR targets up to t; its in-bar token is pos // conv_stride, matching the
    per-bar mean-pool boundaries in VC4KModel.encode. A BAR target points at the first audio
    token of the bar it opens. Rows whose target falls past the audio (e.g. the closing BAR) are
    dropped via `valid`. Returns (center, valid, bar) -- bar is the per-row content-bar index,
    used to put the summary-target mass on the row's own bar -- or None when there is nothing to
    impose.
    """
    bar_slots = example.bar_slots
    if not bar_slots:
        return None
    offset, running = [], 0
    for slots in bar_slots:
        offset.append(running)
        running += slots // conv_stride
    if running <= 0:
        return None
    offset_t = torch.tensor(offset, dtype=torch.long, device=device)
    is_bar = head_target == HEAD_BAR
    bar = torch.cumsum(is_bar.long(), dim=0)
    pos = (head_target - HEAD_POS_BASE).clamp_min(0) // conv_stride
    bar_clamped = bar.clamp(max=len(offset) - 1)
    center = offset_t[bar_clamped] + pos
    valid = (bar < len(offset)) & (center < audio_len)
    return center, valid, bar


def attention_alignment_loss(attn_layers, center, valid, audio_len, sigma, device,
                             summary_mass: float = 0.0, summary_center=None):
    """Cross-entropy between cross-attention and a target over the whole memory.

    The target is a normalised Gaussian over the audio tokens centred on the row's true token.
    summary_mass is the share of target mass spread uniformly over the per-bar summaries; the
    historic 0.0 puts none there, which -- because the loss was scored on a softmax slice -- drives
    their attention to exactly zero (STYLE-AUDIT.md 1). With summary_mass > 0, attending to a
    summary is no longer a loss increase, so the decoder can keep the local alignment and use the
    global context. audio_len is the number of audio tokens (memory length minus summaries). Each
    decoder layer is supervised with the same target and the losses averaged.
    """
    if not attn_layers or center is None or not bool(valid.any()):
        return torch.zeros((), device=device)
    tokens = torch.arange(audio_len, dtype=torch.float32, device=device)
    chosen = center[valid].float().unsqueeze(1)
    target = torch.exp(-0.5 * ((tokens.unsqueeze(0) - chosen) / sigma) ** 2)
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-9)
    n_summaries = attn_layers[0].shape[-1] - audio_len
    if n_summaries > 0:
        pad = target.new_zeros((target.shape[0], n_summaries))
        if summary_mass > 0.0:
            target = target * (1.0 - summary_mass)
            if summary_center is None:
                # Uniform over every bar: this is what the B1 arm did, and it teaches a spread over
                # all summaries -- a global average that is invariant to which bar is which (the
                # measured sink). Kept as the fallback.
                pad.fill_(summary_mass / n_summaries)
            else:
                # Put the mass on the row's OWN bar (0.6) and its neighbours (0.2 each), so the
                # decoder has to read the bar-specific summary rather than a constant average.
                own = summary_center.clamp(0, n_summaries - 1).unsqueeze(1)
                pad.scatter_add_(1, own, torch.full_like(own, summary_mass * 0.6, dtype=pad.dtype))
                for delta, share in ((-1, 0.2), (1, 0.2)):
                    shifted = (summary_center + delta).clamp(0, n_summaries - 1).unsqueeze(1)
                    pad.scatter_add_(
                        1, shifted, torch.full_like(shifted, summary_mass * share, dtype=pad.dtype))
        target = torch.cat([target, pad], dim=1)
    losses = []
    for attn in attn_layers:
        q = attn[0][valid].float().clamp_min(1e-9)
        losses.append(-(target * torch.log(q)).sum(dim=1).mean())
    return torch.stack(losses).mean()

def onset_prior_loss(pos_logits, bar_index, priors, weight=None):
    """Mean NLL of each bar's music-onset distribution under the position head.

    For every POS row, ``bar_index`` names the content bar it belongs to and ``priors[bar]`` is
    that bar's normalised positive log-mel flux over its 1/48 slots (dataset.onset_prior_for_bars).
    The term is ``-sum_p o_p log p(p)``, so minimising it pushes the position-head mass toward the
    slots where the music actually starts. batch_loss adds it at ``onset_weight`` on top of the
    unchanged one-hot position CE, which keeps the true row pinned. Zero when no prior is available
    (e.g. crops built before this field existed).
    """
    if not priors or pos_logits.numel() == 0:
        return torch.zeros((), device=pos_logits.device)
    logp = F.log_softmax(pos_logits.float(), dim=-1)
    s_max = min(max((len(p) for p in priors), default=0), logp.shape[1])
    if s_max <= 0:
        return torch.zeros((), device=pos_logits.device)
    padded = torch.zeros((len(priors), s_max), device=logp.device, dtype=torch.float32)
    for bar, prior in enumerate(priors):
        count = min(len(prior), s_max)
        if count:
            padded[bar, :count] = torch.as_tensor(prior[:count], device=logp.device)
    # bar_index is derived from the token stream and should always be in range; clamp so a
    # malformed example fails as a wrong loss rather than an index error mid-run.
    bar_index = bar_index.clamp(min=0, max=len(priors) - 1)
    selected = padded[bar_index]
    nll = logp[:, :s_max]
    if weight is not None:
        selected = selected * weight[:s_max].unsqueeze(0)
    return -(selected * nll).sum(dim=-1).mean()


def chord_count_loss(state_logits, state_target):
    # Moment matching of the expected number of active keys in each POS row.
    # state_logits is [N, COLUMNS, STATE_CLASSES], state_target [N, COLUMNS] over the POS
    # rows of one sequence. The predicted count is sum over columns of P(state != none); the
    # loss is smooth-L1 against the true non-none count. Unlike the per-cell cross-entropy this
    # supervises only the row's chord size and is invariant to which column is active, so it
    # generalises to any COLUMNS and cannot fight the per-column decision. It is the training-time
    # cure for an over-dispersed state softmax (the 'too many simultaneous notes' symptom).
    if state_logits.numel() == 0:
        return torch.zeros((), device=state_logits.device)
    probs = F.softmax(state_logits.float(), dim=-1)
    pred = (1.0 - probs[..., NONE]).sum(dim=-1)
    true = (state_target != NONE).to(torch.float32).sum(dim=-1)
    return F.smooth_l1_loss(pred, true)




def jack_penalty(state_logits, state_target, slots, max_gap=12):
    # Same-column repeat penalty for consecutive POS rows closer than max_gap grid slots.
    # active[i, c] is P(column c is active at row i); a repeat costs sum_c active[i-1]*active[i].
    # Only the excess over the chart's own repeats is penalised, so real jacks are not
    # suppressed. Rows are ordered by absolute grid slot, so a gap across a bar is handled.
    if state_logits.numel() == 0 or state_logits.shape[0] < 2:
        return torch.zeros((), device=state_logits.device)
    probs = F.softmax(state_logits.float(), dim=-1)
    active = 1.0 - probs[..., NONE]
    truth = (state_target != NONE).to(torch.float32)
    gaps = slots[1:] - slots[:-1]
    near = (gaps > 0) & (gaps <= max_gap)
    if not bool(near.any()):
        return torch.zeros((), device=state_logits.device)
    predicted = (active[:-1] * active[1:]).sum(dim=-1)
    observed = (truth[:-1] * truth[1:]).sum(dim=-1)
    excess = (predicted - observed).clamp_min(0.0)[near]
    return excess.mean()




def plan_match_loss(model, struct_logits, state_logits, head_target, plan_profile,
                    n_bars, device, mask=None, window_valid=None):
    """Moment matching of the realised density against the window plan (v4a.1 A2).

    Rows: the expected number of POS rows in a window is the sum of P(POS) over that window's
    decoder steps. Density: each POS row contributes P(POS) * E[count] from the state head, where
    count is press/release events (tap + hold head + hold tail, no HOLD_BODY), the same random
    variable the plan's second channel regresses. Both are differentiable, so this trains the
    decoder to *realise* the plan rather than merely predict it. Compared in the plan's normalised
    space (log1p/scale), which is where the regression target lives.

    mask selects decoder positions that belong to the objective (self-prefix uses the continuation
    only); window_valid selects windows whose every selected row is in the objective. A partially
    masked window is dropped rather than compared with the full-window plan, which would bias the
    target downward.
    """
    if not plan_profile or model.plan_window_bars <= 0:
        return torch.zeros((), device=device)
    windows = len(plan_profile)
    width = model.plan_window_bars
    bar = (torch.cumsum((head_target == HEAD_BAR).long(), dim=0) - 1).clamp_min(0)
    window = (bar // width).clamp(max=windows - 1)
    p_pos = F.softmax(struct_logits.float(), dim=-1)[:, 1]
    if mask is not None:
        p_pos = p_pos * mask.to(p_pos.dtype)
    if model.state_head == "joint":
        p_state = F.softmax(state_logits.float(), dim=-1)
        expected_k = (p_state * model.plan_state_events.unsqueeze(0)).sum(dim=-1)
    else:
        # Independent heads only expose cell occupancy; the plan bias requires the joint head.
        p_state = F.softmax(state_logits.float(), dim=-1)
        expected_k = (1.0 - p_state[..., NONE]).sum(dim=-1)
    rows = torch.zeros(windows, device=device).index_add(0, window, p_pos)
    cells = torch.zeros(windows, device=device).index_add(0, window, p_pos * expected_k)
    bars = torch.tensor(
        [min(width, n_bars - index * width) for index in range(windows)],
        dtype=torch.float32, device=device,
    ).clamp_min(1.0)
    target = torch.tensor(plan_profile, dtype=torch.float32, device=device)
    if window_valid is not None:
        keep_window = window_valid.to(device).bool()
        if not bool(keep_window.any()):
            return torch.zeros((), device=device)
        rows = rows[keep_window]
        cells = cells[keep_window]
        bars = bars[keep_window]
        target = target[keep_window]
    rows_per_bar = rows / bars
    cells_per_row = cells / rows.clamp_min(1e-6)
    return (F.huber_loss(torch.log1p(rows_per_bar) / PLAN_ROWS_SCALE, target[:, 0], delta=1.0)
            + F.huber_loss(torch.log1p(cells_per_row), target[:, 1], delta=1.0))


def plan_level_loss(model, plan_hat, example, device, cells_weight: float = 1.0):
    """Chart-level absolute density for the plan head (v4a.4).

    The per-window Huber can look fine on average while every window is shrunk toward the mean:
    the predicted profile has the right shape but its chart-level rows/bar and cells/row are low.
    This term denormalises the prediction, aggregates it over the whole chart (windows weighted by
    bars, cells weighted by predicted rows) and matches the chart's own means in log space.
    """
    if plan_hat is None or not example.plan_profile or example.n_bars <= 0:
        return torch.zeros((), device=device)
    width = model.plan_window_bars
    windows = plan_hat.shape[1]
    bars = torch.tensor(
        [min(width, example.n_bars - index * width) for index in range(windows)],
        dtype=torch.float32, device=device,
    ).clamp_min(1.0)
    values = plan_hat[0]
    # A randomly initialised head can output negative normalised values; expm1 then goes below
    # zero and log1p gives NaN. Clamp the input and floor the density so the loss is always finite.
    rows = torch.expm1(PLAN_ROWS_SCALE * values[:, 0].clamp(min=-0.5, max=2.5)).clamp_min(0.05) * bars
    per_row = torch.expm1(
        PLAN_CELLS_SCALE * values[:, 1].clamp(min=-0.5, max=4.0)).clamp_min(0.05)
    predicted_rows = rows.sum() / bars.sum()
    predicted_per_row = (per_row * rows).sum() / rows.sum().clamp_min(1e-6)
    head_target = torch.tensor(example.head_ids[1:], dtype=torch.long, device=device)
    state_target = torch.tensor(example.state_ids[1:], dtype=torch.long, device=device)
    row_count = (head_target >= HEAD_POS_BASE).float().sum()
    # Press and release events, excluding the HOLD_BODY placeholder cells.
    target_count = ((state_target == TAP) | (state_target == HOLD_HEAD)
                    | (state_target == HOLD_TAIL)).float().sum()
    gold_rows = row_count / float(example.n_bars)
    gold_per_row = target_count / row_count.clamp_min(1.0)
    return (F.huber_loss(torch.log1p(predicted_rows), torch.log1p(gold_rows), delta=1.0)
            + cells_weight * F.huber_loss(
                torch.log1p(predicted_per_row), torch.log1p(gold_per_row), delta=1.0))


def hold_tail_loss(state_logits, state_target):
    # Extra NLL on the HOLD_TAIL class only at columns whose true state is HOLD_TAIL.
    # The shared state CE treats every non-none state alike, so the rare tail can be outvoted by
    # NONE/HOLD_BODY and a hold is never closed -- the abandoned holds (holds ending at the song
    # end) seen at T=1.0. This pushes the tail probability up without touching columns that are
    # not at a hold end, so the head/body decisions are left to the ordinary CE.
    mask = state_target == HOLD_TAIL
    if not bool(mask.any()):
        return torch.zeros((), device=state_logits.device)
    logp = F.log_softmax(state_logits.float(), dim=-1)
    return -logp[mask][..., HOLD_TAIL].mean()


UNKNOWN_DIFFICULTY = -1.0   # sentinel for "conditioning withheld" (difficulty dropout)


def batch_loss(
    model: VC4KModel,
    example: Example,
    device: str = "cpu",
    band: int | None = None,
    enc_band: int | None = None,
    struct_weight: torch.Tensor | None = None,
    pos_weight: torch.Tensor | None = None,
    state_weight: torch.Tensor | None = None,
    aux_weight: float = 0.0,
    difficulty_dropout: float = 0.0,
    align_weight: float = 0.0,
    align_sigma: float = 1.5,
    align_summary_mass: float = 0.0,
    onset_weight: float = 0.0,
    chord_weight: float = 0.0,
    jack_weight: float = 0.0,
    tail_weight: float = 0.0,
    msd_weight: float = 0.0,
    msd_target=None,
    plan_weight: float = 0.0,
    plan_teacher_prob: float = 1.0,
    plan_dropout: float = 0.0,
    match_weight: float = 0.0,
    plan_gain: float = 1.0,
    plan_channel_gain=None,
    plan_level_weight: float = 0.0,
    plan_cells_weight: float = 1.0,
    return_parts: bool = False,
    generator=None,
):
    """Teacher-forced cross-entropy over the discrete head and, on POS rows, the key states.

    pos_weight and state_weight are optional per-class weight vectors (see class_weights) that
    counter the majority-class collapse of the position and key-state heads. The structural head is
    deliberately left unweighted so the balanced position objective cannot distort whether the
    decoder advances to the next bar (ISSUE-RECORD ISS-08). aux_weight adds a per-bar
    density loss: the encoder bar summary must predict log1p(notes in that bar), which pushes note
    density to follow the audio instead of only the difficulty scalar (ISSUE-RECORD ISS-15).
    difficulty_dropout replaces the scalar with a sentinel for a random fraction of steps so the
    model cannot lean on it (ISS-15); it needs a generator and is a no-op without one, so
    validation is never perturbed. align_weight adds the supervised cross-attention alignment
    loss: each decoder layer's head-averaged attention must put a Gaussian window on the row's true
    audio token (ISSUE-RECORD ISS-27). It needs the per-bar summaries, so it is a no-op without
    enc_band/bar_slots. onset_weight adds the output-side onset prior: the position distribution is
    pulled toward each bar's positive mel flux on top of the unchanged true-position CE, so the
    decoder is rewarded for placing rows where the music starts. chord_weight adds the chord-count
    moment loss: the row's expected number of active keys must match the true non-none count, which
    damps an over-dispersed state softmax without touching the per-column decision. jack_weight adds
    the same-column repeat penalty: among POS rows closer than 1/4 beat, only repeats the chart does
    not itself make are penalised, which damps the sampled jack rate. tail_weight adds extra NLL on
    the HOLD_TAIL class at true hold ends, so a hold that should close is pushed to emit a tail.
    """
    mel, difficulty, heads, states = example_to_tensors(example, device)
    if difficulty_dropout and generator is not None:
        if float(torch.rand(1, generator=generator)) < difficulty_dropout:
            difficulty = torch.full_like(difficulty, UNKNOWN_DIFFICULTY)

    memory, summaries = model.encode(
        mel, difficulty, enc_band=enc_band, meter=example.meter,
        bar_slots=example.bar_slots, return_bar_summaries=True,
    )
    msd_loss = torch.zeros((), device=device)
    if msd_weight:
        if msd_target is None:
            raise ValueError("msd_weight > 0 but no msd_target was supplied")
        target = torch.as_tensor(msd_target, dtype=torch.float32, device=device).view(1, -1)
        prediction = model.predict_msd(memory)
        if prediction.shape != target.shape:
            raise ValueError(
                "MSD target shape {} does not match head output {}".format(
                    tuple(target.shape), tuple(prediction.shape)))
        msd_loss = F.huber_loss(prediction, target, delta=1.0)
    # Windowed plan (v4a): regress the profile from the pooled memory, then condition the decoder
    # on the gold profile (teacher) or the prediction. Plan dropout zeroes the vector so the
    # audio-only path survives; the projection is zero-initialised, so this is a no-op at step 0.
    need_plan = plan_weight > 0.0 or plan_level_weight > 0.0 or match_weight > 0.0
    plan_hat = model.predict_plan(memory, example.bar_slots) if need_plan else None
    plan_loss = torch.zeros((), device=device)
    plan_for_decoder = None
    plan_windows = 0
    if plan_hat is not None:
        if not example.plan_profile:
            raise ValueError(
                "plan_weight/plan_level_weight/match_weight > 0 but this example has no "
                "plan_profile; build examples with plan_window_bars > 0"
            )
        target = torch.tensor(
            example.plan_profile, dtype=torch.float32, device=device).unsqueeze(0)
        count = min(target.shape[1], plan_hat.shape[1])
        if count:
            target = target[:, :count]
            plan_hat = plan_hat[:, :count]
            if plan_weight > 0.0:
                plan_loss = F.huber_loss(plan_hat, target, delta=1.0)
                plan_windows = count
                if generator is not None and float(torch.rand(1, generator=generator)) >= plan_teacher_prob:
                    plan_for_decoder = plan_hat
                else:
                    plan_for_decoder = target
                if plan_dropout and generator is not None and float(torch.rand(1, generator=generator)) < plan_dropout:
                    plan_for_decoder = torch.zeros_like(plan_for_decoder)
    plan_level = torch.zeros((), device=device)
    if plan_level_weight > 0.0 and plan_hat is not None:
        plan_level = plan_level_loss(
            model, plan_hat, example, device, cells_weight=plan_cells_weight)
    outputs = model(
        mel,
        heads[:-1][None],
        states[:-1][None],
        difficulty,
        memory=memory,
        band=band,
        meter=example.meter,
        bar_slots=example.bar_slots,
        return_attn=align_weight > 0.0,
        plan=plan_for_decoder,
        plan_gain=plan_gain,
        plan_channel_gain=plan_channel_gain,
    )
    if align_weight > 0.0:
        struct_logits, pos_logits, state_logits, attn = outputs
    else:
        struct_logits, pos_logits, state_logits = outputs
        attn = None
    struct_logits = struct_logits[0]
    pos_logits = pos_logits[0]
    state_logits = state_logits[0]
    head_target = heads[1:]
    state_target = states[1:]

    is_pos = head_target >= HEAD_POS_BASE
    # Factored head: the structural decision is its own (unweighted) 2-way problem; the position
    # distribution is only defined on POS rows and carries the weighted rhythmic objective.
    struct_loss = F.cross_entropy(struct_logits, is_pos.long(), weight=struct_weight)
    if bool(is_pos.any()):
        pos_loss = F.cross_entropy(
            pos_logits[is_pos], head_target[is_pos] - HEAD_POS_BASE, weight=pos_weight
        )
    else:
        pos_loss = torch.zeros((), device=device)
    head_loss = struct_loss + pos_loss
    if bool(is_pos.any()):
        if model.state_head == "joint":
            weight = joint_class_weight(state_weight) if state_weight is not None else None
            # The joint CE is a sum over the four columns, while the independent head's CE is a
            # mean over cells; divide by COLUMNS so the two objectives have the same scale (at the
            # product initialisation the two losses are then exactly equal).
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
    density_loss = torch.zeros((), device=device)
    if aux_weight and summaries is not None and example.bar_activity:
        count = min(len(example.bar_activity), summaries.shape[1])
        if count:
            log_counts = torch.log1p(
                torch.tensor(example.bar_activity[:count], dtype=torch.float32, device=device)
            )
            predicted = model.bar_count_out(summaries[0, :count]).squeeze(-1)
            density_loss = F.smooth_l1_loss(predicted, log_counts)
    align_loss = torch.zeros((), device=device)
    if align_weight and attn is not None:
        # Works with or without summaries: when encode returns none, the audio is the whole memory
        # and the alignment target is audio-only (so a no-summary arm keeps the same supervision).
        n_summaries = summaries.shape[1] if summaries is not None else 0
        audio_len = memory.shape[1] - n_summaries
        target = alignment_index(example, head_target, model.conv_stride, audio_len, device)
        if target is not None:
            center, valid, bar = target
            align_loss = attention_alignment_loss(
                attn, center, valid, audio_len, align_sigma, device,
                summary_mass=align_summary_mass,
                summary_center=bar[valid],
            )
    onset_loss = torch.zeros((), device=device)
    if onset_weight and example.bar_onset_prior and bool(is_pos.any()):
        # The bar each POS target belongs to is the running count of BAR targets up to it; a POS
        # row sits inside content bar `bar`, never the closing BAR (which is not a POS target).
        bar_index = torch.cumsum((head_target == HEAD_BAR).long(), dim=0)[is_pos]
        onset_loss = onset_prior_loss(
            pos_logits[is_pos], bar_index, example.bar_onset_prior, weight=pos_weight
        )
    # Auxiliary per-column state losses always see per-column distributions; for a joint head that
    # is the log-marginal, so softmax over it recovers the column marginals exactly.
    aux_state = state_logits
    if model.state_head == "joint" and (chord_weight or jack_weight or tail_weight):
        aux_state = model.state_marginal_logits(state_logits)
    chord_loss = torch.zeros((), device=device)
    if chord_weight and bool(is_pos.any()):
        chord_loss = chord_count_loss(aux_state[is_pos], state_target[is_pos])
    jack_loss = torch.zeros((), device=device)
    if jack_weight and bool(is_pos.any()):
        # Absolute grid slot of each POS row: bar index * grid-per-bar + in-bar position.
        bar = torch.cumsum((head_target == HEAD_BAR).long(), dim=0)[is_pos]
        pos = head_target[is_pos] - HEAD_POS_BASE
        slots = bar * (R * (example.meter or 4)) + pos
        jack_loss = jack_penalty(aux_state[is_pos], state_target[is_pos], slots)
    tail_loss = torch.zeros((), device=device)
    if tail_weight and bool(is_pos.any()):
        tail_loss = hold_tail_loss(aux_state[is_pos], state_target[is_pos])
    match_loss = torch.zeros((), device=device)
    if match_weight and example.plan_profile:
        # Match the plan actually fed to the decoder, not a different gold target in the two
        # branches: self-prefix and the teacher-forced half must train the same conditioning signal.
        match_profile = example.plan_profile
        if plan_for_decoder is not None:
            match_plan = plan_for_decoder.detach()
            if plan_channel_gain is not None:
                gain = torch.as_tensor(
                    plan_channel_gain, dtype=match_plan.dtype, device=match_plan.device)
                match_plan = match_plan * gain.view(1, 1, -1)
            match_profile = (match_plan * plan_gain).cpu()[0].tolist()
        match_loss = plan_match_loss(
            model, struct_logits, state_logits, head_target, match_profile,
            example.n_bars, device)
    total = (head_loss + state_loss + aux_weight * density_loss
             + align_weight * align_loss + onset_weight * onset_loss
             + chord_weight * chord_loss + jack_weight * jack_loss
             + tail_weight * tail_loss + msd_weight * msd_loss
             + plan_weight * plan_loss
             + match_weight * match_loss + plan_level_weight * plan_level)
    if return_parts:
        parts = {"plan": float(plan_loss.detach()), "windows": plan_windows,
                 "match": float(match_loss.detach()), "level": float(plan_level.detach()),
                 "msd": float(msd_loss.detach())}
        return total, float(head_loss.detach()), float(state_loss.detach()), parts
    return total, float(head_loss.detach()), float(state_loss.detach())


def overfit(
    example: Example,
    *,
    steps: int = 400,
    lr: float = 5e-3,
    d_model: int = 32,
    nhead: int = 2,
    seed: int = 0,
    device: str = "cpu",
    band: int | None = None,
    enc_band: int | None = None,
):
    """Train a tiny model on a single example; return (model, loss history)."""
    torch.manual_seed(seed)
    model = VC4KModel(
        n_mels=example.mel.shape[1],
        d_model=d_model,
        nhead=nhead,
        enc_layers=1,
        dec_layers=1,
        conv_stride=4,
        dropout=0.0,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss, _, _ = batch_loss(model, example, device, band=band, enc_band=enc_band)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return model, history


def build_model(
    *,
    d_model: int = 64,
    nhead: int = 4,
    enc_layers: int = 2,
    dec_layers: int = 2,
    conv_stride: int = 4,
    stem_strides: tuple[int, ...] | None = None,
    dropout: float = 0.1,
    attention: str = "banded",
    n_mels: int = 80,
    max_bars: int = 1024,
    max_audio_tokens: int = 16384,
    max_tokens: int = 16384,
    difficulty_in_decoder: bool = True,
    head_mode: str = "factored",
    state_head: str = "independent",
    use_summaries: bool = True,
    time_embed: bool = False,
    model_version: str = "v1",
    cross_band: int = 32,
    rope: bool = False,
    plan_window_bars: int = 0,
    plan_global_context: bool = False,
    msd_dim: int = 0,
) -> VC4KModel:
    if model_version == "v2":
        from .v2 import V2Model
        return V2Model(
            n_mels=n_mels, d_model=d_model, nhead=nhead, enc_layers=enc_layers,
            dec_layers=dec_layers, conv_stride=conv_stride, stem_strides=stem_strides,
            dropout=dropout, attention=attention, max_bars=max_bars,
            max_audio_tokens=max_audio_tokens, max_tokens=max_tokens,
            difficulty_in_decoder=difficulty_in_decoder, head_mode=head_mode,
            state_head=state_head, cross_band=cross_band, time_embed=time_embed, rope=rope,
            plan_window_bars=plan_window_bars,
            plan_global_context=plan_global_context, msd_dim=msd_dim)
    return VC4KModel(
        n_mels=n_mels,
        d_model=d_model,
        nhead=nhead,
        enc_layers=enc_layers,
        dec_layers=dec_layers,
        conv_stride=conv_stride,
        stem_strides=stem_strides,
        dropout=dropout,
        attention=attention,
        max_bars=max_bars,
        max_audio_tokens=max_audio_tokens,
        max_tokens=max_tokens,
        difficulty_in_decoder=difficulty_in_decoder,
        head_mode=head_mode,
        state_head=state_head,
        use_summaries=use_summaries,
        time_embed=time_embed,
        rope=rope,
        plan_window_bars=plan_window_bars,
        plan_global_context=plan_global_context,
        msd_dim=msd_dim,
    )


def train_steps(
    model: VC4KModel,
    examples,
    *,
    steps: int,
    lr: float = 1e-3,
    band: int | None = 16,
    enc_band: int | None = 64,
    seed: int = 0,
    device: str = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
    start_step: int = 0,
    on_step=None,
    accum: int = 1,
    amp: bool = False,
    struct_weight: torch.Tensor | None = None,
    pos_weight: torch.Tensor | None = None,
    state_weight: torch.Tensor | None = None,
    aux_weight: float = 0.0,
    difficulty_dropout: float = 0.0,
    align_weight: float = 0.0,
    align_sigma: float = 1.5,
    align_summary_mass: float = 0.0,
    onset_weight: float = 0.0,
    chord_weight: float = 0.0,
    jack_weight: float = 0.0,
    tail_weight: float = 0.0,
    plan_weight: float = 0.0,
    plan_teacher_steps: int = 0,
    plan_dropout: float = 0.0,
    match_weight: float = 0.0,
    plan_gain: float = 1.0,
    plan_channel_gain=None,
    plan_level_weight: float = 0.0,
    plan_cells_weight: float = 1.0,
    sample_weights: torch.Tensor | None = None,
):
    """Random-example gradient steps; returns the mean loss of each optimizer step.

    One optimizer step consumes accum micro-batches (random examples) and reports their mean
    loss, so a GPU can use a larger effective batch without padding. amp enables autocast +
    GradScaler on CUDA. Pass an existing optimizer + start_step to resume, and on_step(step, loss,
    head, state, optimizer) to log or checkpoint while training.
    """
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    device_type = torch.device(device).type
    amp = amp and device_type == "cuda"
    scaler = torch.amp.GradScaler(device_type, enabled=True) if amp else None
    generator = torch.Generator().manual_seed(seed + start_step)
    history = []
    model.train()
    for step in range(start_step, steps):
        optimizer.zero_grad()
        total = head = state = 0.0
        plan_total = 0.0
        plan_windows = 0
        match_total = 0.0
        level_total = 0.0
        # Plan teacher forcing decays linearly from the gold profile to the prediction over
        # plan_teacher_steps, then stays at the prediction (the inference-time regime).
        plan_teacher_prob = 0.0
        if plan_weight > 0.0 and plan_teacher_steps > 0:
            plan_teacher_prob = max(0.0, 1.0 - step / float(plan_teacher_steps))
        for _ in range(accum):
            if sample_weights is not None:
                index = int(torch.multinomial(sample_weights, 1, generator=generator))
            else:
                index = int(torch.randint(len(examples), (1,), generator=generator))
            with torch.autocast(device_type=device_type, enabled=amp):
                micro_total, micro_head, micro_state, parts = batch_loss(
                    model, examples[index], device, band=band, enc_band=enc_band,
                    struct_weight=struct_weight, pos_weight=pos_weight,
                    state_weight=state_weight,
                    aux_weight=aux_weight, difficulty_dropout=difficulty_dropout,
                    align_weight=align_weight, align_sigma=align_sigma,
                    align_summary_mass=align_summary_mass,
                    onset_weight=onset_weight, chord_weight=chord_weight,
                    jack_weight=jack_weight, tail_weight=tail_weight,
                    plan_weight=plan_weight, plan_teacher_prob=plan_teacher_prob,
                    plan_dropout=plan_dropout, match_weight=match_weight,
                    plan_gain=plan_gain, plan_channel_gain=plan_channel_gain,
                    plan_level_weight=plan_level_weight,
                    plan_cells_weight=plan_cells_weight,
                    return_parts=True,
                    generator=generator,
                )
            if not torch.isfinite(micro_total):
                raise FloatingPointError(
                    "non-finite loss at step {}: {}".format(step + 1, float(micro_total)))
            scaled = micro_total / accum
            if scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            total += float(micro_total.detach()) / accum
            head += micro_head / accum
            state += micro_state / accum
            plan_total += parts["plan"] / accum
            plan_windows += parts["windows"]
            match_total += parts["match"] / accum
            level_total += parts["level"] / accum
        if scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        history.append(total)
        if on_step is not None:
            on_step(step + 1, total, head, state, optimizer,
                    {"plan": plan_total, "windows": plan_windows, "match": match_total,
                     "level": level_total})
    return history


@torch.no_grad()
def mean_loss(model: VC4KModel, examples, *, band=None, enc_band=None, device: str = "cpu") -> float:
    was_training = model.training
    model.eval()
    losses = [
        float(batch_loss(model, example, device, band=band, enc_band=enc_band)[0])
        for example in examples
    ]
    if was_training:
        model.train()
    return sum(losses) / len(losses) if losses else 0.0

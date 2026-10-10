"""Training utilities for the Stage 1 model.

The Stage 1 gate is an **overfit-one-song** smoke test: a tiny model must be able to memorise one
chart's token stream. If it cannot, the schema or the model plumbing is wrong, and it is far
cheaper to find that here than on the server.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .dataset import Example
from .model import STATE_CLASSES, VC4KModel
from .tokenizer import HEAD_POS_BASE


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
    validation is never perturbed.
    """
    mel, difficulty, heads, states = example_to_tensors(example, device)
    if difficulty_dropout and generator is not None:
        if float(torch.rand(1, generator=generator)) < difficulty_dropout:
            difficulty = torch.full_like(difficulty, UNKNOWN_DIFFICULTY)

    memory, summaries = model.encode(
        mel, difficulty, enc_band=enc_band, meter=example.meter,
        bar_slots=example.bar_slots, return_bar_summaries=True,
    )
    struct_logits, pos_logits, state_logits = model(
        mel,
        heads[:-1][None],
        states[:-1][None],
        difficulty,
        memory=memory,
        band=band,
    )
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
    total = head_loss + state_loss + aux_weight * density_loss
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
) -> VC4KModel:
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
        for _ in range(accum):
            index = int(torch.randint(len(examples), (1,), generator=generator))
            with torch.autocast(device_type=device_type, enabled=amp):
                micro_total, micro_head, micro_state = batch_loss(
                    model, examples[index], device, band=band, enc_band=enc_band,
                    struct_weight=struct_weight, pos_weight=pos_weight,
                    state_weight=state_weight,
                    aux_weight=aux_weight, difficulty_dropout=difficulty_dropout,
                    generator=generator,
                )
            scaled = micro_total / accum
            if scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            total += float(micro_total.detach()) / accum
            head += micro_head / accum
            state += micro_state / accum
        if scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        history.append(total)
        if on_step is not None:
            on_step(step + 1, total, head, state, optimizer)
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


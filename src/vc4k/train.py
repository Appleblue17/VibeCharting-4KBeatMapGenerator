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


def example_to_tensors(example: Example, device: str = "cpu"):
    mel = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
    difficulty = torch.tensor([[example.difficulty]], dtype=torch.float32, device=device)
    heads = torch.tensor(example.head_ids, dtype=torch.long, device=device)
    states = torch.tensor(example.state_ids, dtype=torch.long, device=device)
    return mel, difficulty, heads, states


def batch_loss(
    model: VC4KModel,
    example: Example,
    device: str = "cpu",
    band: int | None = None,
    enc_band: int | None = None,
):
    """Teacher-forced cross-entropy over the discrete head and, on POS rows, the key states."""
    mel, difficulty, heads, states = example_to_tensors(example, device)

    head_logits, state_logits = model(
        mel,
        heads[:-1][None],
        states[:-1][None],
        difficulty,
        band=band,
        enc_band=enc_band,
        meter=example.meter,
    )
    head_logits = head_logits[0]
    state_logits = state_logits[0]
    head_target = heads[1:]
    state_target = states[1:]

    head_loss = F.cross_entropy(head_logits, head_target)
    is_pos = head_target >= HEAD_POS_BASE
    if bool(is_pos.any()):
        state_loss = F.cross_entropy(
            state_logits[is_pos].reshape(-1, STATE_CLASSES),
            state_target[is_pos].reshape(-1),
        )
    else:
        state_loss = torch.zeros((), device=device)
    return head_loss + state_loss, float(head_loss.detach()), float(state_loss.detach())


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

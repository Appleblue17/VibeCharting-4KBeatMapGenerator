"""Windowed cross-attention helper that also returns per-row attention probabilities."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..attention import _merge_heads, _project, _with_heads


def banded_cross_attention_with_probs(attention, query, key, value, centers, band: int):
    """Cross-attention over each row's local window, with probabilities for alignment loss.

    Returns ``(output, probs, index, valid)``. ``probs`` is [B, H, L, 2W+1] and ``index`` is
    [B, L, 2W+1]. This path is used only when an alignment loss is active; normal training and
    decoding keep the faster fused-SDPA/gather path in v2.
    """
    q = _with_heads(attention, _project(attention, query, "q"))
    k = _with_heads(attention, _project(attention, key, "k"))
    v = _with_heads(attention, _project(attention, value, "v"))
    batch, heads, length, dim = q.shape
    memory_len = k.shape[2]
    offsets = torch.arange(-band, band + 1, device=q.device)
    index = centers.unsqueeze(-1) + offsets.view(1, 1, -1)          # [B, L, 2W+1]
    valid = (index >= 0) & (index < memory_len)
    safe = index.clamp(0, memory_len - 1)
    gather = safe.unsqueeze(1).unsqueeze(-1).expand(batch, heads, length, 2 * band + 1, dim)
    key_w = torch.gather(k.unsqueeze(2).expand(batch, heads, length, memory_len, dim), 3, gather)
    value_w = torch.gather(v.unsqueeze(2).expand(batch, heads, length, memory_len, dim), 3, gather)
    scores = (q.unsqueeze(-2) * key_w).sum(-1) * (dim ** -0.5)
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    probs = F.softmax(scores, dim=-1)
    out = (probs.unsqueeze(-1) * value_w).sum(-2)
    out = F.linear(_merge_heads(attention, out), attention.out_proj.weight, attention.out_proj.bias)
    return out, probs, index, valid


def window_alignment_loss(probs, index, valid, centers, row_valid=None, sigma: float = 1.5):
    """Gaussian NLL of each row's true audio token inside its attention window."""
    if probs.numel() == 0:
        return probs.new_zeros(())
    target = torch.exp(-0.5 * ((index.float() - centers.float().unsqueeze(-1)) / sigma) ** 2)
    target = target.masked_fill(~valid, 0.0)
    denom = target.sum(dim=-1, keepdim=True)
    target = target / denom.clamp_min(1e-9)
    logp = torch.log(probs.clamp_min(1e-9))
    loss = -(target.unsqueeze(1) * logp).sum(dim=-1).mean(dim=1)  # [B, L]
    keep = valid.any(dim=-1)
    if row_valid is not None:
        keep = keep & row_valid.bool()
    if not bool(keep.any()):
        return probs.new_zeros(())
    return loss[keep].mean()
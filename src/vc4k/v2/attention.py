"""V2 decoder: banded cross-attention.

The decoder cross-attention reads only a +/-band window of encoder memory around each query's own
musical position, centred on the query's (bar, in-bar) coordinate mapped to an audio token, so no
query ever reads the whole memory. Measured justification (docs/WS-B-ATTENTION.md): the trained
cross-attention puts 99% of its mass within +/-8 audio tokens (95% within +/-16 for a deliberately
widened model), so a band of 16-32 loses almost nothing. The encoder is fully audio-only (no
summary tokens).

The window is evaluated by chunking the query rows and running fused SDPA over the union of each
chunk's windows (see _window_sdpa), so a whole-song sequence costs O(chunk * memory + rows * band)
time, never materialises a per-query window tensor, and does not need a dense score matrix. A
single-row decode step uses a direct gather instead (see _window_gather). The parameter names match
v1's BandedDecoderLayer (multihead_attn etc.), so a v1 checkpoint loads and the band is the only
functional change.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..attention import BandedSelfAttention, _merge_heads, _project, _with_heads


# Above this many query rows the window is run on the union of a query chunk's keys with fused
# SDPA. Below it (per-row decoding, short crops) a single gather of the small window is cheaper:
# the chunk path pays a host sync to size each chunk's key span, which dwarfs one tiny gather.
_SDPA_MIN_ROWS = 64
# Query rows per SDPA call. A chunk's key span is roughly chunk * (memory tokens per row) wide, so
# the chunk pays O(chunk * span) instead of O(chunk * band), but the span is still tiny next to the
# whole memory and SDPA needs no materialised score matrix.
_SDPA_CHUNK = 512


def _window_gather(attention, q, k, v, centers, band, out_proj):
    """Materialise each query's window with one gather over an expanded memory.

    Cheap when the query count is small (one row per decode step), where the window tensor is tiny
    and the per-chunk host syncs of the SDPA path would dominate.
    """
    batch, heads, length, dim = q.shape
    memory_len = k.shape[2]
    offsets = torch.arange(-band, band + 1, device=q.device)
    index = centers.unsqueeze(-1) + offsets.view(1, 1, -1)          # [B, Lq, 2W+1]
    valid = (index >= 0) & (index < memory_len)
    index = index.clamp(0, memory_len - 1)
    gather = index.unsqueeze(1).unsqueeze(-1).expand(batch, heads, length, 2 * band + 1, dim)
    key = torch.gather(
        k.unsqueeze(2).expand(batch, heads, length, memory_len, dim), 3, gather)
    value = torch.gather(
        v.unsqueeze(2).expand(batch, heads, length, memory_len, dim), 3, gather)
    scores = (q.unsqueeze(-2) * key).sum(-1) * (dim ** -0.5)        # [B, H, Lq, 2W+1]
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    probs = F.dropout(F.softmax(scores, dim=-1), p=attention.dropout, training=attention.training)
    out = (probs.unsqueeze(-1) * value).sum(-2)
    return F.linear(_merge_heads(attention, out), out_proj.weight, out_proj.bias)


def _window_sdpa(attention, q, k, v, centers, band, out_proj):
    """Chunk the queries and run each chunk's windowed softmax with fused SDPA.

    A chunk's key span is the union of its queries' windows, [min(center) - band, max(center) +
    band]. Those keys are gathered once and shared by every query in the chunk, so the (B, H, Lq,
    2W+1, d) window tensor, its two gathers and its multiply temporaries never exist; SDPA applies
    the mask without materialising scores. Measured on an A40 at L=6000/M=8000 this is 25 ms and
    143 MiB, against 59 ms / 833 MiB for offset accumulation and OOM for the per-query window
    (scripts/bench_banded_cross.py). At L=12000 it is faster than unmasked dense attention.
    """
    batch, heads, length, dim = q.shape
    memory_len = k.shape[2]
    out = torch.empty_like(q)
    dropout = attention.dropout if attention.training else 0.0
    for start in range(0, length, _SDPA_CHUNK):
        stop = min(start + _SDPA_CHUNK, length)
        column = centers[:, start:stop]                                 # [B, rows]
        low, high = torch.stack([column.amin(), column.amax()]).cpu().tolist()
        low = max(int(low) - band, 0)
        high = min(int(high) + band, memory_len - 1)
        index = torch.arange(low, high + 1, device=q.device)
        positions = index.view(1, 1, -1)
        mask = ((positions >= (column - band).unsqueeze(-1))
                & (positions <= (column + band).unsqueeze(-1)))
        mask = mask.unsqueeze(1).expand(batch, heads, stop - start, index.numel())
        out[:, :, start:stop] = F.scaled_dot_product_attention(
            q[:, :, start:stop], k[:, :, index], v[:, :, index],
            attn_mask=mask, dropout_p=dropout)
    return F.linear(_merge_heads(attention, out), out_proj.weight, out_proj.bias)


def _banded_cross_heads(attention: nn.MultiheadAttention, q, k, v, centers, band: int):
    """Windowed cross-attention from already head-split q/k/v and per-query centers.

    q: [B, H, Lq, dh]; k/v: [B, H, Lm, dh]; centers: [B, Lq] token indices. Keys outside
    [center-band, center+band] are masked, so a query never reads the whole memory. Both paths
    compute the same softmax over the same keys; the SDPA one runs for a whole training sequence and
    the gather one for the single-row decode step.
    """
    if q.shape[2] >= _SDPA_MIN_ROWS:
        return _window_sdpa(attention, q, k, v, centers, band, attention.out_proj)
    return _window_gather(attention, q, k, v, centers, band, attention.out_proj)


def banded_cross_attention(attention: nn.MultiheadAttention, query, key, value, centers, band: int):
    """Project q/k/v then run the windowed cross-attention (see _banded_cross_heads)."""
    q = _with_heads(attention, _project(attention, query, "q"))
    k = _with_heads(attention, _project(attention, key, "k"))
    v = _with_heads(attention, _project(attention, value, "v"))
    return _banded_cross_heads(attention, q, k, v, centers, band)


class V2DecoderLayer(nn.Module):
    """Pre-norm decoder layer: banded self-attention + banded cross-attention.

    Same parameter names as v1's BandedDecoderLayer (self_attn, multihead_attn, linear1/2,
    norm1/2/3, dropout1/2/3) so checkpoints are interchangeable.
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float,
                 cross_band: int, rope: bool = False):
        super().__init__()
        self.cross_band = int(cross_band)
        self.self_attn = BandedSelfAttention(
            d_model, nhead, dropout=dropout, batch_first=True, rope=rope)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = F.relu
        self.norm_first = True

    def forward(self, tgt, memory, centers, tgt_mask=None):
        normed = self.norm1(tgt)
        tgt = tgt + self.dropout1(
            self.self_attn(normed, normed, normed, attn_mask=tgt_mask, need_weights=False)[0]
        )
        normed = self.norm2(tgt)
        tgt = tgt + self.dropout2(
            banded_cross_attention(self.multihead_attn, normed, memory, memory, centers, self.cross_band)
        )
        return tgt + self.dropout3(
            self.linear2(self.dropout(self.activation(self.linear1(self.norm3(tgt)))))
        )


class V2DecoderStack(nn.Module):
    """nn.TransformerDecoder-shaped container so dec.layers.N keys are preserved."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, tgt, memory, centers, tgt_mask=None):
        for layer in self.layers:
            tgt = layer(tgt, memory, centers, tgt_mask=tgt_mask)
        return tgt

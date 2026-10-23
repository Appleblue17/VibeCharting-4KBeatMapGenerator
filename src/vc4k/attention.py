"""Banded self-attention: score only the keys the mask actually allows.

The dense masks in model.py encode *which* (query, key) pairs are visible but force PyTorch to
materialise the full T x T score matrix (and its backward buffers), so a whole song still costs
O(T^2) time and memory. Those masks have a lot of structure, so the exact same softmax can be
computed while touching only the allowed keys:

* encoder audio query   -> a symmetric window of audio keys plus every per-bar summary
* encoder summary query -> every key
* decoder query         -> its causal window plus every preceding BAR row

The encoder therefore costs O(T * (band + bars)) and the decoder O(T * (band + bars)) instead of
O(T^2). Nothing changes mathematically: the banded output is the softmax of exactly the keys the
dense mask keeps, so the dense and banded paths agree to floating-point tolerance.

Local windows are accumulated offset by offset (a strided view of the padded keys, times the query
and summed over the head dimension) rather than materialising a (batch, heads, length, window,
dim) window tensor. That keeps the activation memory linear: each offset saves only cheap views,
and the running output is built through adds, which autograd does not retain.

BandedSelfAttention subclasses nn.MultiheadAttention so its parameters keep the same names and a
checkpoint trained with either path loads into the other.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rotary(x: torch.Tensor, positions: torch.Tensor, *, base: float = 10000.0) -> torch.Tensor:
    """Rotary position embedding applied to head-split q or k: (B, H, L, dim) x (L,).

    Pairs the two halves of the head dimension and rotates pair j by angle position * base^(-2j/dim).
    The dot product of a rotated query and key then depends only on their position difference, so
    the model sees relative distances with no learned position table. dim must be even.
    """
    dim = x.shape[-1]
    if dim % 2:
        raise ValueError("RoPE needs an even head dimension, got {}".format(dim))
    half = dim // 2
    inv_freq = torch.exp(
        -math.log(base) * torch.arange(half, device=x.device, dtype=torch.float32) / half
    )
    angle = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    cos = angle.cos()[None, None, :, :]
    sin = angle.sin()[None, None, :, :]
    first, second = x[..., :half], x[..., half:]
    rotated = torch.cat([first * cos - second * sin, first * sin + second * cos], dim=-1)
    return rotated.to(x.dtype)


@dataclass
class BandSpec:
    """Describes the sparse key set for one self-attention call.

    kind is "encoder" or "decoder". Encoder specs carry the audio/summary split; decoder specs
    carry the per-row BAR flag (the decoder mask is causal and data-dependent).
    """

    kind: str
    band: int
    audio_len: int = 0
    n_bars: int = 0
    is_bar: torch.Tensor | None = None


def _project(attention: nn.MultiheadAttention, x: torch.Tensor, part: str) -> torch.Tensor:
    """Read one of MultiheadAttention's packed query/key/value projections."""
    edge = attention.embed_dim
    start, end = {"q": (0, edge), "k": (edge, 2 * edge), "v": (2 * edge, 3 * edge)}[part]
    bias = None if attention.in_proj_bias is None else attention.in_proj_bias[start:end]
    return F.linear(x, attention.in_proj_weight[start:end], bias)


def _with_heads(attention: nn.MultiheadAttention, x: torch.Tensor) -> torch.Tensor:
    batch, length, embed = x.shape
    return x.view(batch, length, attention.num_heads, embed // attention.num_heads).transpose(1, 2)


def _merge_heads(attention: nn.MultiheadAttention, x: torch.Tensor) -> torch.Tensor:
    batch, heads, length, dim = x.shape
    return x.transpose(1, 2).reshape(batch, length, heads * dim)


def _attend(attention, query, key, value):
    """Multi-head attention with already-projected, head-split query/key/value tensors."""
    out = F.scaled_dot_product_attention(query, key, value)
    return F.linear(_merge_heads(attention, out), attention.out_proj.weight, attention.out_proj.bias)


def _head_dim(attention: nn.MultiheadAttention) -> int:
    return attention.embed_dim // attention.num_heads


def _pad_windows(x: torch.Tensor, size: int, causal: bool) -> torch.Tensor:
    """Pad (B, H, L, d) so that windows can be read as [t, t + size).

    Causal: pad only on the left, so the window for row t is keys [t - size + 1, t].
    Symmetric: pad both sides, so the window is centered on t.
    """
    if causal:
        return F.pad(x, (0, 0, size - 1, 0))
    half = size // 2
    return F.pad(x, (0, 0, half, size - 1 - half))


def _windowed_logits(q: torch.Tensor, padded_k: torch.Tensor, size: int, scale: float) -> torch.Tensor:
    """(B, H, L, size) scores of each query against its local window in padded_k."""
    length = q.shape[2]
    scores = [(q * padded_k[:, :, offset:offset + length]).sum(dim=-1) for offset in range(size)]
    return torch.stack(scores, dim=-1) * scale


def _windowed_output(probs: torch.Tensor, padded_v: torch.Tensor, size: int) -> torch.Tensor:
    """Weighted sum of each query's local window values (probs is (B, H, L, size))."""
    length = probs.shape[2]
    out = probs[..., 0:1] * padded_v[:, :, 0:length]
    for offset in range(1, size):
        out = out + probs[..., offset:offset + 1] * padded_v[:, :, offset:offset + length]
    return out


def _window_mask(length: int, size: int, causal: bool, device) -> torch.Tensor:
    """(length, size) bool: which window slots hold a real key (False on the padded edges)."""
    rows = torch.arange(length, device=device)
    if causal:
        offsets = torch.arange(size, device=device)
        return offsets[None, :] >= (size - 1) - rows[:, None]
    half = size // 2
    keys = rows[:, None] + (torch.arange(size, device=device) - half)[None, :]
    return (keys >= 0) & (keys < length)


def _encoder_banded(attention, q, k, v, spec: BandSpec) -> torch.Tensor:
    audio_len, n_bars, band = spec.audio_len, spec.n_bars, spec.band
    scale = _head_dim(attention) ** -0.5
    parts = []

    if audio_len:
        qa = q[:, :, :audio_len]
        size = 2 * band + 1
        k_pad = _pad_windows(k[:, :, :audio_len], size, causal=False)
        v_pad = _pad_windows(v[:, :, :audio_len], size, causal=False)
        logits = _windowed_logits(qa, k_pad, size, scale)
        logits = logits.masked_fill(~_window_mask(audio_len, size, False, q.device), float("-inf"))
        if n_bars:
            summary_logits = torch.einsum("bhqd,bhsd->bhqs", qa, k[:, :, audio_len:]) * scale
            logits = torch.cat([logits, summary_logits], dim=-1)
        probs = F.dropout(F.softmax(logits, dim=-1), p=attention.dropout, training=attention.training)
        out = _windowed_output(probs[..., :size], v_pad, size)
        if n_bars:
            out = out + torch.einsum("bhqs,bhsd->bhqd", probs[..., size:], v[:, :, audio_len:])
        parts.append(out)

    if n_bars:
        qs = q[:, :, audio_len:]
        logits = torch.einsum("bhsd,bhtd->bhst", qs, k) * scale
        probs = F.dropout(F.softmax(logits, dim=-1), p=attention.dropout, training=attention.training)
        parts.append(torch.einsum("bhst,bhtd->bhsd", probs, v))

    return torch.cat(parts, dim=2)


def _decoder_banded(attention, q, k, v, spec: BandSpec) -> torch.Tensor:
    band = spec.band
    is_bar = spec.is_bar
    if is_bar is None:
        raise ValueError("decoder BandSpec needs is_bar")
    batch, heads, length, dim = q.shape
    scale = _head_dim(attention) ** -0.5
    device = q.device

    k_pad = _pad_windows(k, band, causal=True)
    v_pad = _pad_windows(v, band, causal=True)
    logits = _windowed_logits(q, k_pad, band, scale)
    logits = logits.masked_fill(~_window_mask(length, band, True, device), float("-inf"))

    bar_positions = [torch.nonzero(is_bar[b], as_tuple=False).flatten() for b in range(batch)]
    n_max = max((p.numel() for p in bar_positions), default=0)
    if n_max == 0:
        probs = F.dropout(F.softmax(logits, dim=-1), p=attention.dropout, training=attention.training)
        return _windowed_output(probs, v_pad, band)

    index = q.new_zeros(batch, n_max, dtype=torch.long)
    valid = torch.zeros(batch, n_max, dtype=torch.bool, device=device)
    for b, positions in enumerate(bar_positions):
        count = positions.numel()
        if count:
            index[b, :count] = positions
            valid[b, :count] = True
    gather = index[:, None, :, None].expand(batch, heads, n_max, dim)
    k_bars = k.gather(2, gather)
    v_bars = v.gather(2, gather)
    bar_logits = torch.einsum("bhqd,bhmd->bhqm", q, k_bars) * scale

    # A BAR inside the local window is already covered there; only add it here when it is older
    # than the window, so the union is scored exactly once (matching the dense mask local | bar).
    rows = torch.arange(length, device=device)
    allow = valid[:, None, :] & (index[:, None, :] <= (rows - band)[None, :, None])
    bar_logits = bar_logits.masked_fill(~allow[:, None, :, :], float("-inf"))

    logits = torch.cat([logits, bar_logits], dim=-1)
    probs = F.dropout(F.softmax(logits, dim=-1), p=attention.dropout, training=attention.training)
    out = _windowed_output(probs[..., :band], v_pad, band)
    return out + torch.einsum("bhqm,bhmd->bhqd", probs[..., band:], v_bars)


class BandedSelfAttention(nn.MultiheadAttention):
    """MultiheadAttention that understands a BandSpec attention mask.

    With a BandSpec it scores only the allowed keys; with a normal tensor mask (the dense
    reference path) or None it delegates to the standard implementation, so both modes share one
    set of parameters.
    """

    def __init__(self, *args, rope: bool = False, rope_base: float = 10000.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.rope = bool(rope)
        self.rope_base = float(rope_base)

    def _banded(self, query, key, value, spec: BandSpec) -> torch.Tensor:
        q = _with_heads(self, _project(self, query, "q"))
        k = _with_heads(self, _project(self, key, "k"))
        v = _with_heads(self, _project(self, value, "v"))
        if self.rope:
            if spec.kind == "encoder" and spec.n_bars:
                raise NotImplementedError(
                    "RoPE is not defined for the summary-token encoder layout; v3 has no summaries"
                )
            positions = torch.arange(q.shape[2], device=q.device)
            q = apply_rotary(q, positions, base=self.rope_base)
            k = apply_rotary(k, positions, base=self.rope_base)
        if spec.kind == "encoder":
            out = _encoder_banded(self, q, k, v, spec)
        elif spec.kind == "decoder":
            out = _decoder_banded(self, q, k, v, spec)
        else:
            raise ValueError("unknown BandSpec kind: {}".format(spec.kind))
        return F.linear(_merge_heads(self, out), self.out_proj.weight, self.out_proj.bias)

    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        if isinstance(attn_mask, BandSpec):
            if key_padding_mask is not None:
                raise NotImplementedError("banded attention does not support key_padding_mask")
            if is_causal:
                raise ValueError("banded attention derives causality from its BandSpec")
            return self._banded(query, key, value, attn_mask), None
        if self.rope:
            # The dense path exists only as the reference implementation for the banded path; RoPE
            # lives in the banded kernel, so silently falling through would drop the positions.
            raise NotImplementedError("RoPE requires a BandSpec attention mask")
        return super().forward(
            query,
            key,
            value,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )


class BandedEncoderLayer(nn.Module):
    """A pre-norm transformer encoder layer (same math and parameter names as torch's)."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float,
                 rope: bool = False):
        super().__init__()
        self.self_attn = BandedSelfAttention(
            d_model, nhead, dropout=dropout, batch_first=True, rope=rope)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu
        self.norm_first = True

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        normed = self.norm1(src)
        src = src + self.dropout1(
            self.self_attn(
                normed, normed, normed, attn_mask=src_mask,
                key_padding_mask=src_key_padding_mask, need_weights=False,
            )[0]
        )
        return src + self.dropout2(
            self.linear2(self.dropout(self.activation(self.linear1(self.norm2(src)))))
        )


class BandedDecoderLayer(nn.Module):
    """A pre-norm transformer decoder layer (same math and parameter names as torch's)."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float,
                 rope: bool = False):
        super().__init__()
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

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                return_attn=False):
        """One pre-norm decoder layer.

        return_attn makes the cross-attention distribution available for the supervised
        alignment loss (ISSUE-RECORD ISS-27). It is off by default so the training fast path and
        every existing caller are unchanged; the weights are head-averaged and live over the whole
        memory (audio tokens + per-bar summaries).
        """
        normed = self.norm1(tgt)
        tgt = tgt + self.dropout1(
            self.self_attn(
                normed, normed, normed, attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask, need_weights=False,
            )[0]
        )
        normed = self.norm2(tgt)
        if return_attn:
            cross, attn = self.multihead_attn(
                normed, memory, memory, attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
                need_weights=True, average_attn_weights=True,
            )
        else:
            attn = None
            cross = self.multihead_attn(
                normed, memory, memory, attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask, need_weights=False,
            )[0]
        tgt = tgt + self.dropout2(cross)
        tgt = tgt + self.dropout3(
            self.linear2(self.dropout(self.activation(self.linear1(self.norm3(tgt)))))
        )
        return (tgt, attn) if return_attn else tgt


class EncoderStack(nn.Module):
    """nn.TransformerEncoder-shaped container so enc.layers.N keys are preserved."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, src, mask=None):
        for layer in self.layers:
            src = layer(src, src_mask=mask)
        return src


class DecoderStack(nn.Module):
    """nn.TransformerDecoder-shaped container so dec.layers.N keys are preserved."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, tgt, memory, tgt_mask=None, return_attn=False):
        """Run every decoder layer, optionally collecting each cross-attention distribution."""
        weights = []
        for layer in self.layers:
            if return_attn:
                tgt, attn = layer(tgt, memory, tgt_mask=tgt_mask, return_attn=True)
                weights.append(attn)
            else:
                tgt = layer(tgt, memory, tgt_mask=tgt_mask)
        return (tgt, weights) if return_attn else tgt

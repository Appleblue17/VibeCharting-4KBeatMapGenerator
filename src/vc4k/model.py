"""Our chart model: audio encoder + causal token decoder.

Stage 1 shape (ARCHITECTURE.md section 6): a multi-rate conv stem over the beat-aligned mel, a
small transformer encoder, and a causal transformer decoder with two output heads — a discrete
BAR/POS/EOS head and four per-key state heads.

Full attention is used inside a training crop; the banded local + per-bar-summary mask for
whole-song inference is a mask swap, not a different model. Greedy decode here recomputes the
prefix each step (no KV cache) — fine for the smoke test; a cache lands with the training loop.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import COLUMNS, HEAD_BAR, HEAD_EOS, HEAD_POS_BASE, R

STATE_CLASSES = 5
MAX_METER = 16
MAX_POS = R * MAX_METER


def _project(attention: nn.MultiheadAttention, x: torch.Tensor, part: str) -> torch.Tensor:
    """Read one of MultiheadAttention's packed query/key/value projections."""
    edge = attention.embed_dim
    start, end = {"q": (0, edge), "k": (edge, 2 * edge), "v": (2 * edge, 3 * edge)}[part]
    bias = None if attention.in_proj_bias is None else attention.in_proj_bias[start:end]
    return F.linear(x, attention.in_proj_weight[start:end], bias)


def _with_heads(attention: nn.MultiheadAttention, x: torch.Tensor) -> torch.Tensor:
    batch, length, embed = x.shape
    return x.view(batch, length, attention.num_heads, embed // attention.num_heads).transpose(1, 2)


def _attend(attention, query, key, value):
    """Multi-head attention with already-projected, head-split query/key/value tensors."""
    out = F.scaled_dot_product_attention(query, key, value)
    merged = out.transpose(1, 2).reshape(out.shape[0], out.shape[2], out.shape[1] * out.shape[3])
    return F.linear(merged, attention.out_proj.weight, attention.out_proj.bias)


class _DecoderKVCache:
    """Incremental decoder state.

    Self-attention keeps the exact set the banded mask allows: every preceding BAR row plus the
    most recent band - 1 rows. Cross-attention caches the encoder memory once. Rows are processed
    one at a time, so decoding is linear in rows instead of the prefix-recompute.
    """

    def __init__(self, decoder: nn.TransformerDecoder, memory: torch.Tensor):
        self.self_k = [[] for _ in decoder.layers]
        self.self_v = [[] for _ in decoder.layers]
        self.indices = [[] for _ in decoder.layers]
        self.is_bar = [[] for _ in decoder.layers]
        self.memory_k = []
        self.memory_v = []
        for layer in decoder.layers:
            if not layer.norm_first:
                raise NotImplementedError("cached decoding assumes norm_first=True")
            attention = layer.multihead_attn
            self.memory_k.append(_with_heads(attention, _project(attention, memory, "k")))
            self.memory_v.append(_with_heads(attention, _project(attention, memory, "v")))

    def step(self, index: int, layer, x: torch.Tensor, position: int, is_bar: bool, band: int):
        attention = layer.self_attn
        normalised = layer.norm1(x)
        query = _with_heads(attention, _project(attention, normalised, "q"))
        key = _with_heads(attention, _project(attention, normalised, "k"))
        value = _with_heads(attention, _project(attention, normalised, "v"))

        keep = [
            slot
            for slot, past in enumerate(self.indices[index])
            if self.is_bar[index][slot] or past > position - band
        ]
        self.self_k[index] = [self.self_k[index][slot] for slot in keep] + [key]
        self.self_v[index] = [self.self_v[index][slot] for slot in keep] + [value]
        self.indices[index] = [self.indices[index][slot] for slot in keep] + [position]
        self.is_bar[index] = [self.is_bar[index][slot] for slot in keep] + [is_bar]

        keys = torch.cat(self.self_k[index], dim=2)
        values = torch.cat(self.self_v[index], dim=2)
        x = x + layer.dropout1(_attend(attention, query, keys, values))

        cross = layer.multihead_attn
        query = _with_heads(cross, _project(cross, layer.norm2(x), "q"))
        x = x + layer.dropout2(_attend(cross, query, self.memory_k[index], self.memory_v[index]))

        activation = getattr(layer, "activation", F.relu)
        x = x + layer.dropout3(
            layer.linear2(layer.dropout(activation(layer.linear1(layer.norm3(x)))))
        )
        return x


class ConvBlock(nn.Module):
    """Conv -> GroupNorm -> GELU, with a same-shape residual when possible (ConvNeXt flavour)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2
        )
        self.norm = nn.GroupNorm(1, out_channels)
        self.act = nn.GELU()
        self.residual = in_channels == out_channels and stride == 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.norm(self.conv(x)))
        return y + x if self.residual else y


class ConvStem(nn.Module):
    """Mel frames -> a coarser sequence of audio tokens.

    With strides unset this is the original two-conv stem (one stride-1 conv, then one strided
    conv). With strides set it builds a ConvNeXt-style stack of ConvBlocks, e.g. (1, 2, 2, 2) or
    (4, 2, 2); the total stride is their product.
    """

    def __init__(self, n_mels: int, d_model: int, stride: int = 4, strides=None):
        super().__init__()
        if strides:
            self.strides = tuple(int(s) for s in strides)
            blocks = []
            in_channels = n_mels
            for layer_stride in self.strides:
                blocks.append(ConvBlock(in_channels, d_model, stride=layer_stride))
                in_channels = d_model
            self.net = nn.Sequential(*blocks)
        else:
            self.strides = (1, stride)
            self.net = nn.Sequential(
                nn.Conv1d(n_mels, d_model, 5, padding=2),
                nn.GELU(),
                nn.Conv1d(d_model, d_model, 5, stride=stride, padding=2),
                nn.GELU(),
            )
        self.total_stride = 1
        for layer_stride in self.strides:
            self.total_stride *= layer_stride

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.net(mel.transpose(1, 2))
        return x.transpose(1, 2)


def banded_encoder_mask(length: int, band: int, device) -> torch.Tensor:
    """Symmetric local-attention mask for the audio encoder (audio is non-causal)."""
    idx = torch.arange(length, device=device)
    allowed = (idx[None, :] - idx[:, None]).abs() <= band
    mask = torch.zeros((length, length), device=device)
    mask.masked_fill_(~allowed, float("-inf"))
    return mask


def banded_causal_mask(head_in: torch.Tensor, band: int) -> torch.Tensor:
    """Local band plus all preceding BAR tokens (the per-bar global summaries).

    Causal by construction. BAR positions are taken from the first batch row, which is exact
    for a single training example and for same-layout batches; padded variable-length batches
    will need a per-example mask.
    """
    length = head_in.shape[1]
    idx = torch.arange(length, device=head_in.device)
    causal = idx[None, :] <= idx[:, None]
    local = (idx[:, None] - idx[None, :]) < band
    is_bar = (head_in[0] == HEAD_BAR)[None, :].expand(length, length)
    allowed = causal & (local | is_bar)
    mask = torch.zeros((length, length), device=head_in.device)
    mask.masked_fill_(~allowed, float("-inf"))
    return mask


def encoder_mask_with_summaries(audio_len: int, n_bars: int, band: int, device) -> torch.Tensor:
    """Audio tokens attend within a local band; summary tokens and every token<->summary pair are
    fully connected. Summary tokens live at indices [audio_len, audio_len + n_bars)."""
    total = audio_len + n_bars
    idx = torch.arange(total, device=device)
    is_summary_row = idx[:, None] >= audio_len
    is_summary_col = idx[None, :] >= audio_len
    band_ok = (idx[:, None] - idx[None, :]).abs() <= band
    allowed = is_summary_row | is_summary_col | band_ok
    mask = torch.zeros((total, total), device=device)
    mask.masked_fill_(~allowed, float("-inf"))
    return mask


class VC4KModel(nn.Module):
    def __init__(
        self,
        *,
        n_mels: int = 80,
        d_model: int = 128,
        nhead: int = 4,
        enc_layers: int = 2,
        dec_layers: int = 2,
        conv_stride: int = 4,
        stem_strides: tuple[int, ...] | None = None,
        dropout: float = 0.1,
        max_pos: int = MAX_POS,
        max_audio_tokens: int = 16384,
        max_tokens: int = 16384,
    ):
        super().__init__()
        self.max_pos = max_pos
        head_vocab = HEAD_POS_BASE + max_pos
        self.head_vocab = head_vocab
        self.stem = ConvStem(n_mels, d_model, conv_stride, strides=stem_strides)
        self.conv_stride = self.stem.total_stride
        self.enc_pos = nn.Embedding(max_audio_tokens, d_model)
        self.bar_pos = nn.Embedding(256, d_model)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model, nhead, d_model * 4, dropout, batch_first=True, norm_first=True
            ),
            enc_layers,
        )
        self.head_emb = nn.Embedding(head_vocab, d_model)
        self.state_emb = nn.Embedding(STATE_CLASSES, d_model)
        self.dec_pos = nn.Embedding(max_tokens, d_model)
        self.diff = nn.Linear(1, d_model)
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model, nhead, d_model * 4, dropout, batch_first=True, norm_first=True
            ),
            dec_layers,
        )
        self.head_out = nn.Linear(d_model, head_vocab)
        self.state_out = nn.Linear(d_model, COLUMNS * STATE_CLASSES)

    def encode(
        self,
        mel: torch.Tensor,
        difficulty: torch.Tensor,
        enc_band: int | None = None,
        meter: int | None = None,
        bar_slots: list[int] | None = None,
    ) -> torch.Tensor:
        x = self.stem(mel)
        frames = x.shape[1]
        x = x + self.enc_pos(torch.arange(frames, device=x.device))
        x = x + self.diff(difficulty).unsqueeze(1)

        # Local band + one global summary token per bar. bar_slots gives each bar's mel slots
        # (R * meter), so meter changes work; without it we assume one constant meter.
        if enc_band is not None and (bar_slots or meter):
            if bar_slots:
                counts = [slots // self.conv_stride for slots in bar_slots if slots > 0]
            else:
                tokens_per_bar = (R * meter) // self.conv_stride
                counts = [tokens_per_bar] * (frames // tokens_per_bar)
            n_bars = len(counts)
            total = sum(counts)
            if n_bars >= 1 and total <= frames:
                audio = x[:, :total]
                summaries = []
                offset = 0
                for count in counts:
                    summaries.append(audio[:, offset : offset + count].mean(dim=1))
                    offset += count
                summaries = torch.stack(summaries, dim=1)
                summaries = summaries + self.bar_pos(torch.arange(n_bars, device=x.device))
                x = torch.cat([audio, summaries], dim=1)
                mask = encoder_mask_with_summaries(total, n_bars, enc_band, x.device)
                return self.enc(x, mask=mask)

        mask = banded_encoder_mask(frames, enc_band, x.device) if enc_band else None
        return self.enc(x, mask=mask)

    def forward(
        self,
        mel: torch.Tensor,
        head_in: torch.Tensor,
        state_in: torch.Tensor,
        difficulty: torch.Tensor,
        memory: torch.Tensor | None = None,
        band: int | None = None,
        enc_band: int | None = None,
        meter: int | None = None,
        bar_slots: list[int] | None = None,
    ):
        if memory is None:
            memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        batch, length = head_in.shape
        x = self.head_emb(head_in)
        x = x + self.state_emb(state_in).sum(dim=2)
        x = x + self.dec_pos(torch.arange(length, device=x.device))
        x = x + self.diff(difficulty).unsqueeze(1)
        if band is None:
            causal = nn.Transformer.generate_square_subsequent_mask(length, device=x.device)
        else:
            causal = banded_causal_mask(head_in, band)
        x = self.dec(x, memory, tgt_mask=causal)
        head_logits = self.head_out(x)
        state_logits = self.state_out(x).view(batch, length, COLUMNS, STATE_CLASSES)
        return head_logits, state_logits

    def _pick_next(self, head_logits, state_logits, meter: int):
        """Greedy next token and its per-key states from the last row's logits."""
        logits = head_logits[0, -1].clone()
        logits[HEAD_POS_BASE + R * meter :] = float("-inf")
        nxt = int(torch.argmax(logits))
        if nxt in (HEAD_BAR, HEAD_EOS):
            return nxt, [0] * COLUMNS
        # A POS row must carry at least one non-none state (LITERATURE-REVIEW.md 7.3).
        row = state_logits[0, -1].clone()
        row[:, 0] = float("-inf")
        best = [int(v) for v in state_logits[0, -1].argmax(dim=-1)]
        if not any(best):
            key = int(row.max(dim=-1).values.argmax())
            best[key] = int(row[key].argmax())
        return nxt, best

    @torch.no_grad()
    def generate(
        self,
        mel: torch.Tensor,
        difficulty: torch.Tensor,
        *,
        max_steps: int = 512,
        meter: int = 4,
        band: int | None = None,
        enc_band: int | None = None,
        bar_slots: list[int] | None = None,
        max_bars: int | None = None,
        use_cache: bool = True,
    ):
        """Greedy decode. Returns (head_ids, state_ids); starts with the stream's first BAR.

        use_cache runs the incremental KV-cache path. max_bars stops after that many bars, which
        keeps a model that has not learned EOS from running past the song length.
        """
        decode = self._generate_cached if use_cache else self._generate_uncached
        return decode(
            mel, difficulty, max_steps=max_steps, meter=meter, band=band,
            enc_band=enc_band, bar_slots=bar_slots, max_bars=max_bars,
        )

    @torch.no_grad()
    def _generate_uncached(
        self, mel, difficulty, *, max_steps, meter, band, enc_band, bar_slots=None, max_bars=None
    ):
        self.eval()
        device = mel.device
        memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        heads = [HEAD_BAR]
        states = [[0] * COLUMNS]
        bars = 1
        for _ in range(max_steps):
            head_in = torch.tensor([heads], device=device)
            state_in = torch.tensor([states], device=device)
            head_logits, state_logits = self.forward(
                mel, head_in, state_in, difficulty, memory=memory, band=band
            )
            nxt, best = self._pick_next(head_logits, state_logits, meter)
            if nxt == HEAD_BAR and max_bars is not None and bars >= max_bars:
                break
            heads.append(nxt)
            states.append(best)
            if nxt == HEAD_BAR:
                bars += 1
            if nxt == HEAD_EOS:
                break
        return heads, states

    @torch.no_grad()
    def _generate_cached(
        self, mel, difficulty, *, max_steps, meter, band, enc_band, bar_slots=None, max_bars=None
    ):
        self.eval()
        device = mel.device
        band = 10**9 if band is None else band
        memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        cache = _DecoderKVCache(self.dec, memory)
        heads = [HEAD_BAR]
        states = [[0] * COLUMNS]
        bars = 1
        for position in range(max_steps):
            previous_head = heads[-1]
            x = self.head_emb(torch.tensor([[previous_head]], device=device))
            x = x + self.state_emb(torch.tensor([[states[-1]]], device=device)).sum(dim=2)
            x = x + self.dec_pos(torch.tensor([position], device=device))
            x = x + self.diff(difficulty).unsqueeze(1)
            is_bar = previous_head == HEAD_BAR
            for index, layer in enumerate(self.dec.layers):
                x = cache.step(index, layer, x, position, is_bar, band)
            head_logits = self.head_out(x)
            state_logits = self.state_out(x).view(1, 1, COLUMNS, STATE_CLASSES)
            nxt, best = self._pick_next(head_logits, state_logits, meter)
            if nxt == HEAD_BAR and max_bars is not None and bars >= max_bars:
                break
            heads.append(nxt)
            states.append(best)
            if nxt == HEAD_BAR:
                bars += 1
            if nxt == HEAD_EOS:
                break
        return heads, states

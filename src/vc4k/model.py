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

from .tokenizer import COLUMNS, HEAD_BAR, HEAD_EOS, HEAD_POS_BASE, R

STATE_CLASSES = 5
MAX_METER = 16
MAX_POS = R * MAX_METER


class ConvStem(nn.Module):
    """Multi-rate stem: mel frames -> a coarser sequence of audio tokens."""

    def __init__(self, n_mels: int, d_model: int, stride: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_mels, d_model, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, 5, stride=stride, padding=2),
            nn.GELU(),
        )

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
        dropout: float = 0.1,
        max_pos: int = MAX_POS,
        max_audio_tokens: int = 4096,
        max_tokens: int = 8192,
    ):
        super().__init__()
        self.max_pos = max_pos
        self.conv_stride = conv_stride
        head_vocab = HEAD_POS_BASE + max_pos
        self.head_vocab = head_vocab
        self.stem = ConvStem(n_mels, d_model, conv_stride)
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
    ) -> torch.Tensor:
        x = self.stem(mel)
        frames = x.shape[1]
        x = x + self.enc_pos(torch.arange(frames, device=x.device))
        x = x + self.diff(difficulty).unsqueeze(1)

        # Local band + one global summary token per bar (bar length in audio tokens is
        # (R * meter) / conv_stride, so crops that are whole bars divide evenly).
        if enc_band is not None and meter:
            tokens_per_bar = (R * meter) // self.conv_stride
            n_bars = frames // tokens_per_bar
            if n_bars >= 1:
                audio = x[:, : n_bars * tokens_per_bar]
                summaries = audio.reshape(x.shape[0], n_bars, tokens_per_bar, -1).mean(dim=2)
                summaries = summaries + self.bar_pos(torch.arange(n_bars, device=x.device))
                x = torch.cat([audio, summaries], dim=1)
                mask = encoder_mask_with_summaries(audio.shape[1], n_bars, enc_band, x.device)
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
    ):
        if memory is None:
            memory = self.encode(mel, difficulty, enc_band, meter)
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
    ):
        """Greedy decode. Returns (head_ids, state_ids); starts with the stream's first BAR."""
        self.eval()
        device = mel.device
        memory = self.encode(mel, difficulty, enc_band, meter)
        heads = [HEAD_BAR]
        states = [[0] * COLUMNS]
        for _ in range(max_steps):
            head_in = torch.tensor([heads], device=device)
            state_in = torch.tensor([states], device=device)
            head_logits, state_logits = self.forward(
                mel, head_in, state_in, difficulty, memory=memory, band=band
            )
            logits = head_logits[0, -1].clone()
            logits[HEAD_POS_BASE + R * meter :] = float("-inf")
            nxt = int(torch.argmax(logits))
            heads.append(nxt)
            if nxt in (HEAD_BAR, HEAD_EOS):
                states.append([0] * COLUMNS)
            else:
                # A POS row must carry at least one non-none state (LITERATURE-REVIEW.md 7.3).
                row = state_logits[0, -1].clone()
                row[:, 0] = float("-inf")
                best = [int(v) for v in state_logits[0, -1].argmax(dim=-1)]
                if not any(best):
                    key = int(row.max(dim=-1).values.argmax())
                    best[key] = int(row[key].argmax())
                states.append(best)
            if nxt == HEAD_EOS:
                break
        return heads, states

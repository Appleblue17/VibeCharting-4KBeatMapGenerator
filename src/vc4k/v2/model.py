"""V2 model: audio-only encoder + causal decoder with banded cross-attention and a joint state head.

One clean implementation of the three accepted changes (docs/PLAN-STYLE-FIXES.md):
  * joint 5^4-way state head (WS-A);
  * no per-bar summary tokens (WS-B2: measured to be a permutation-invariant global bias);
  * banded cross-attention (WS-D), so attention cost is linear in the song length.

Subclasses VC4KModel to reuse the encoder, output heads and decoding machinery; only the decoder
stack (cross-attention) and the generate paths that feed it per-query window centres are replaced.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..attention import BandSpec, _attend, _project, _with_heads, apply_rotary
from ..model import VC4KModel, banded_causal_mask
from ..tokenizer import COLUMNS, HEAD_BAR, HEAD_POS_BASE, HOLD_HEAD, HOLD_TAIL, R
from .attention import V2DecoderLayer, V2DecoderStack, _banded_cross_heads


class V2DecoderKVCache:
    """Incremental decoder state with banded cross-attention.

    Self-attention is cached exactly as in v1 (band plus every preceding BAR row). Cross-attention
    caches the whole (audio-only) memory once and, per step, reads only the window around the query's
    own musical position, so decoding is O(rows * band) instead of O(rows * memory).
    """

    def __init__(self, decoder, memory: torch.Tensor):
        self.self_k = [[] for _ in decoder.layers]
        self.self_v = [[] for _ in decoder.layers]
        self.indices = [[] for _ in decoder.layers]
        self.is_bar = [[] for _ in decoder.layers]
        self.memory_k = []
        self.memory_v = []
        for layer in decoder.layers:
            attention = layer.multihead_attn
            self.memory_k.append(_with_heads(attention, _project(attention, memory, "k")))
            self.memory_v.append(_with_heads(attention, _project(attention, memory, "v")))

    def step(self, index, layer, x, position, is_bar, band, center):
        attention = layer.self_attn
        normalised = layer.norm1(x)
        query = _with_heads(attention, _project(attention, normalised, "q"))
        key = _with_heads(attention, _project(attention, normalised, "k"))
        value = _with_heads(attention, _project(attention, normalised, "v"))
        if getattr(attention, "rope", False):
            # Cached keys are stored already rotated at their own positions; only the new row and
            # its key need rotating here, at the same absolute row index forward() would use.
            at = torch.tensor([position], device=x.device)
            query = apply_rotary(query, at, base=attention.rope_base)
            key = apply_rotary(key, at, base=attention.rope_base)

        keep = [
            slot for slot, past in enumerate(self.indices[index])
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
        x = x + layer.dropout2(_banded_cross_heads(
            cross, query, self.memory_k[index], self.memory_v[index], center, layer.cross_band))

        activation = getattr(layer, "activation", F.relu)
        x = x + layer.dropout3(
            layer.linear2(layer.dropout(activation(layer.linear1(layer.norm3(x))))))
        return x


class V2Model(VC4KModel):
    def __init__(self, *, d_model: int = 128, nhead: int = 4, enc_layers: int = 2,
                 dec_layers: int = 2, cross_band: int = 32, dropout: float = 0.1,
                 state_head: str = "joint", rope: bool = False, **kwargs):
        # use_summaries is not a v2 option: the encoder is always audio-only. The band centre
        # needs the query's (bar, in-bar) coordinate, so time_embed is mandatory.
        kwargs.pop("use_summaries", None)
        kwargs["time_embed"] = True
        # v2 is defined as the joint-state-head model; ignore any independent-head request.
        state_head = "joint"
        super().__init__(
            d_model=d_model, nhead=nhead, enc_layers=enc_layers, dec_layers=dec_layers,
            dropout=dropout, state_head=state_head, use_summaries=False, rope=rope, **kwargs)
        self.model_version = "v2"
        self.cross_band = int(cross_band)
        self.dec = V2DecoderStack([
            V2DecoderLayer(d_model, nhead, d_model * 4, dropout, self.cross_band, rope=rope)
            for _ in range(dec_layers)
        ])

    def _band_centers(self, head_in: torch.Tensor, bar_slots, meter, memory_len: int) -> torch.Tensor:
        """Audio-token window centre for every query row, from its own (bar, in-bar) coordinate."""
        bar, inbar = self._infer_time(head_in)
        # The BAR input carries the reserved max_pos in in-bar; its window is the bar start.
        inbar = torch.where(inbar == self.max_pos, torch.zeros_like(inbar), inbar)
        if bar_slots:
            prefix = [0]
            for span in bar_slots:
                prefix.append(prefix[-1] + int(span))
            starts = torch.tensor(prefix, dtype=torch.long, device=head_in.device)
            start = starts[bar.clamp(max=len(prefix) - 1)]
        else:
            start = bar * (R * (meter or 4))
        center = (start + inbar) // self.conv_stride
        return center.clamp(0, max(memory_len - 1, 0))

    def forward(self, mel, head_in, state_in, difficulty, memory=None, band=None, enc_band=None,
                meter=None, bar_slots=None, return_attn=False, plan=None, plan_gain=1.0,
                plan_channel_gain=None):
        if memory is None:
            memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        if plan is None and self.plan_window_bars > 0:
            plan = self.predict_plan(memory, bar_slots)
        batch, length = head_in.shape
        bar_coord, inbar_coord = self._infer_time(head_in)
        x = self._decoder_input(
            head_in, state_in, difficulty, torch.arange(length, device=head_in.device),
            bar_coord=bar_coord, inbar_coord=inbar_coord)
        x = self._add_plan_embedding(
            x, plan, bar_coord, plan_gain=plan_gain, plan_channel_gain=plan_channel_gain)
        if band is None:
            causal = nn.Transformer.generate_square_subsequent_mask(length, device=x.device)
        elif self.attention == "banded":
            causal = BandSpec(kind="decoder", band=band, is_bar=head_in == HEAD_BAR)
        else:
            causal = banded_causal_mask(head_in, band)
        centers = self._band_centers(head_in, bar_slots, meter, memory.shape[1])
        x = self.dec(x, memory, centers, tgt_mask=causal)
        struct_logits, pos_logits = self._head_logits(x)
        state_logits = self._state_logits(x)
        return struct_logits, pos_logits, state_logits

    @torch.no_grad()
    def _generate_uncached(self, mel, difficulty, *, bars, max_steps, meter, band, enc_band,
                           bar_slots=None, temperature=0.0, top_k=0, generator=None,
                           struct_log=None, pos_log=None, state_log=None, role_decode="marginal",
                           max_hold_beats=None, guard_report=None, plan=None, plan_gain=1.0,
                           plan_channel_gain=None, struct_bias=0.0):
        self.eval()
        device = mel.device
        memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        if plan is None and self.plan_window_bars > 0:
            plan = self.predict_plan(memory, bar_slots)
        bar_spans = list(bar_slots) if bar_slots else None
        prefix = self._slot_prefix(bar_spans, bars, meter)
        heads = [HEAD_BAR]
        states = [[0] * COLUMNS]
        emitted = 1
        used: set[int] = set()
        last_pos = -1
        open_holds: dict[int, tuple[int, int, int]] = {}
        for _ in range(max_steps):
            head_in = torch.tensor([heads], device=device)
            state_in = torch.tensor([states], device=device)
            struct_logits, pos_logits, state_logits = self.forward(
                mel, head_in, state_in, difficulty, memory=memory, band=band,
                meter=meter, bar_slots=bar_slots, plan=plan, plan_gain=plan_gain,
                plan_channel_gain=plan_channel_gain)
            struct_logits = self._bias_struct(struct_logits, struct_bias)
            nxt, best = self._pick(role_decode, struct_logits, pos_logits, state_logits,
                                   bar_spans, emitted, meter, used, last_pos, open_holds,
                                   temperature, top_k, generator, struct_log, pos_log, state_log)
            if nxt == HEAD_BAR:
                emitted += 1
                used = set()
                last_pos = -1
                heads.append(nxt)
                states.append(best)
                if emitted > bars:
                    break
            else:
                last_pos = nxt - HEAD_POS_BASE
                used.add(last_pos)
                bar_index = max(emitted - 1, 0)
                slot = self._abs_slot(prefix, bar_spans, bar_index, last_pos, meter)
                best = self._apply_hold_guard(
                    best, open_holds, slot, bar_index, last_pos, max_hold_beats, guard_report)
                heads.append(nxt)
                states.append(best)
                for column, state in enumerate(best):
                    if state == HOLD_HEAD:
                        open_holds[column] = (slot, bar_index, last_pos)
                    elif state == HOLD_TAIL:
                        open_holds.pop(column, None)
        return heads, states

    @torch.no_grad()
    def _generate_cached(self, mel, difficulty, *, bars, max_steps, meter, band, enc_band,
                         bar_slots=None, temperature=0.0, top_k=0, generator=None,
                         struct_log=None, pos_log=None, state_log=None, role_decode="marginal",
                         max_hold_beats=None, guard_report=None, plan=None, plan_gain=1.0,
                         plan_channel_gain=None, struct_bias=0.0):
        self.eval()
        device = mel.device
        band = 10**9 if band is None else band
        memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        if plan is None and self.plan_window_bars > 0:
            plan = self.predict_plan(memory, bar_slots)
        bar_spans = list(bar_slots) if bar_slots else None
        prefix = self._slot_prefix(bar_spans, bars, meter)
        cache = V2DecoderKVCache(self.dec, memory)
        memory_len = memory.shape[1]
        heads = [HEAD_BAR]
        states = [[0] * COLUMNS]
        emitted = 1
        used: set[int] = set()
        last_pos = -1
        open_holds: dict[int, tuple[int, int, int]] = {}
        prev_slot = 0
        for position in range(max_steps):
            previous_head = heads[-1]
            bar_coord = torch.tensor([[max(emitted - 1, 0)]], device=device)
            inbar = self.max_pos if previous_head == HEAD_BAR else max(last_pos, 0)
            inbar_coord = torch.tensor([[inbar]], device=device)
            x = self._decoder_input(
                torch.tensor([[previous_head]], device=device),
                torch.tensor([[states[-1]]], device=device),
                difficulty,
                torch.tensor([position], device=device),
                bar_coord=bar_coord,
                inbar_coord=inbar_coord,
            )
            x = self._add_plan_embedding(
                x, plan, bar_coord, plan_gain=plan_gain,
                plan_channel_gain=plan_channel_gain)
            is_bar = previous_head == HEAD_BAR
            center = torch.tensor(
                [[min(prev_slot // self.conv_stride, max(memory_len - 1, 0))]], device=device)
            for index, layer in enumerate(self.dec.layers):
                x = cache.step(index, layer, x, position, is_bar, band, center)
            struct_logits, pos_logits = self._head_logits(x)
            state_logits = self._state_logits(x)
            struct_logits = self._bias_struct(struct_logits, struct_bias)
            nxt, best = self._pick(role_decode, struct_logits, pos_logits, state_logits,
                                   bar_spans, emitted, meter, used, last_pos, open_holds,
                                   temperature, top_k, generator, struct_log, pos_log, state_log)
            if nxt == HEAD_BAR:
                emitted += 1
                used = set()
                last_pos = -1
                heads.append(nxt)
                states.append(best)
                prev_slot = self._abs_slot(prefix, bar_spans, max(emitted - 1, 0), 0, meter)
                if emitted > bars:
                    break
            else:
                last_pos = nxt - HEAD_POS_BASE
                used.add(last_pos)
                bar_index = max(emitted - 1, 0)
                slot = self._abs_slot(prefix, bar_spans, bar_index, last_pos, meter)
                best = self._apply_hold_guard(
                    best, open_holds, slot, bar_index, last_pos, max_hold_beats, guard_report)
                heads.append(nxt)
                states.append(best)
                prev_slot = slot
                for column, state in enumerate(best):
                    if state == HOLD_HEAD:
                        open_holds[column] = (slot, bar_index, last_pos)
                    elif state == HOLD_TAIL:
                        open_holds.pop(column, None)
        return heads, states

    def _pick(self, role_decode, struct_logits, pos_logits, state_logits, bar_spans, emitted,
              meter, used, last_pos, open_holds, temperature, top_k, generator,
              struct_log, pos_log, state_log, bar_gate=0.0, bar_gate_min_rows=1):
        """Role/state pick, shared by both generate paths."""
        max_pos = self._max_pos_for_bar(bar_spans, emitted, R * meter)
        gate_pos = 0
        if bar_gate > 0 and max_pos > 1 and len(used) >= bar_gate_min_rows and last_pos >= 0:
            # "Early BAR" guard: once a bar has content, require one row at/after a fraction of
            # the bar before it may close. A bar with no rows is a legitimate break, so it is
            # never gated; a short/truncated bar clamps to its last slot.
            target = int(round(max_pos * float(bar_gate)))
            target = max(1, min(target, max_pos - 1))
            if target > last_pos:
                gate_pos = target
        if role_decode == "marginal":
            struct_lp, pos_lp = self.head_factors(struct_logits, pos_logits, struct_log, pos_log)
            return self._pick_next_marginal(
                struct_lp[0, -1], pos_lp[0, -1], state_logits, max_pos, used,
                last_pos=last_pos, open_holds=open_holds,
                temperature=temperature, top_k=top_k, generator=generator, state_log=state_log,
                bar_gate_pos=gate_pos)
        head_logits = self.head_log_probs(
            struct_logits, pos_logits, struct_log=struct_log, pos_log=pos_log)
        return self._pick_next(
            head_logits, state_logits, max_pos, used,
            last_pos=last_pos, open_holds=open_holds,
            temperature=temperature, top_k=top_k, generator=generator, state_log=state_log,
            bar_gate_pos=gate_pos)

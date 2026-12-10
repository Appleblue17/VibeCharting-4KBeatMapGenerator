"""v5: style-conditioned, window-plan chart model.

Version isolation: v5 subclasses V2Model and only replaces the decoder stack/conditioning path.
Existing v1/v2 checkpoints and training code are untouched.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..attention import BandSpec
from ..model import banded_causal_mask, joint_class_weight, warm_start_state
from ..tokenizer import COLUMNS, HEAD_BAR, HEAD_POS_BASE, HOLD_HEAD, HOLD_TAIL, R
from ..v2.attention import V2DecoderLayer, banded_cross_attention
from ..v2.model import V2DecoderKVCache, V2Model
from .alignment import banded_cross_attention_with_probs, window_alignment_loss
from .conditioning import (
    FiLMAdapter,
    StyleConditioner,
    WindowPlanEncoder,
    WindowPlanHead,
    n_windows_for,
)


class V5DecoderStack(nn.Module):
    """V2 decoder layers plus per-layer FiLM conditioning."""

    def __init__(self, layers, d_model: int, film_hidden: int):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.film_in = FiLMAdapter(d_model, film_hidden)
        self.films = nn.ModuleList([
            FiLMAdapter(d_model, film_hidden) for _ in self.layers
        ])

    def forward(self, tgt, memory, centers, tgt_mask=None, cond_seq=None,
                align_center=None, align_valid=None, align_sigma=1.5, return_align=False):
        if cond_seq is not None:
            tgt = self.film_in(tgt, cond_seq)
        align_total = tgt.new_zeros(())
        for index, layer in enumerate(self.layers):
            tgt, align = layer(
                tgt, memory, centers, tgt_mask=tgt_mask,
                align_center=align_center, align_valid=align_valid, align_sigma=align_sigma,
            )
            align_total = align_total + align
            if cond_seq is not None:
                tgt = self.films[index](tgt, cond_seq)
        if return_align:
            return tgt, align_total
        return tgt


class V5DecoderLayer(V2DecoderLayer):
    """V2 layer with an optional windowed cross-attention alignment loss."""

    def __init__(self, *args, max_align_rows: int = 512, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_align_rows = int(max_align_rows)

    def forward(self, tgt, memory, centers, tgt_mask=None, align_center=None,
                align_valid=None, align_sigma=1.5):
        normed = self.norm1(tgt)
        tgt = tgt + self.dropout1(
            self.self_attn(normed, normed, normed, attn_mask=tgt_mask, need_weights=False)[0]
        )
        normed = self.norm2(tgt)
        cross = banded_cross_attention(
            self.multihead_attn, normed, memory, memory, centers, self.cross_band,
        )
        align = tgt.new_zeros(())
        if align_center is not None:
            # Only a capped subset of rows is needed for the alignment gradient. The full-row
            # probability gather is quadratic in the wrong dimension and OOMed on long V100 songs.
            valid = align_valid[0] if align_valid is not None else torch.ones(
                align_center.shape[1], dtype=torch.bool, device=align_center.device)
            index = torch.nonzero(valid, as_tuple=False).flatten()
            if index.numel() > self.max_align_rows:
                stride = math.ceil(index.numel() / self.max_align_rows)
                index = index[::stride][: self.max_align_rows]
            if index.numel():
                sub_center = align_center[:, index]
                sub_valid = align_valid[:, index] if align_valid is not None else None
                _, probs, window_index, window_valid = banded_cross_attention_with_probs(
                    self.multihead_attn, normed[:, index], memory, memory,
                    centers[:, index], self.cross_band,
                )
                align = window_alignment_loss(
                    probs, window_index, window_valid, sub_center, row_valid=sub_valid,
                    sigma=align_sigma,
                )
        tgt = tgt + self.dropout2(cross)
        tgt = tgt + self.dropout3(
            self.linear2(self.dropout(self.activation(self.linear1(self.norm3(tgt)))))
        )
        return tgt, align


class V5DecoderKVCache(V2DecoderKVCache):
    """Incremental cache for V5's per-layer conditioning."""

    def __init__(self, decoder: V5DecoderStack, memory: torch.Tensor):
        super().__init__(decoder, memory)
        self.decoder = decoder

    def step(self, index, layer, x, position, is_bar, band, center, cond):
        x = super().step(index, layer, x, position, is_bar, band, center)
        return self.decoder.films[index](x, cond)


class V5Model(V2Model):
    """V2 backbone with masked global style and 8-bar window-plan conditioning."""

    def __init__(self, *, style_dims: int = 7, window_bars: int = 8, window_channels: int = 6,
                 window_layers: int = 2, max_windows: int = 256, film_hidden: int | None = None,
                 window_local_radius: int = 2, **kwargs):
        # v5 owns the plan path; do not build the legacy v4a plan projection.
        kwargs["plan_window_bars"] = 0
        super().__init__(**kwargs)
        self.model_version = "v5"
        self.style_dims = int(style_dims)
        self.window_bars = int(window_bars)
        self.window_channels = int(window_channels)
        self.max_windows = int(max_windows)
        template = self.dec.layers[0]
        d_model = template.norm1.normalized_shape[0]
        film_hidden = film_hidden or d_model * 2
        # Rebuild the layers so each one can return its cross-attention alignment when asked.
        # Existing v2 layer weights are loaded by load_v2_backbone().
        layers = [
            V5DecoderLayer(
                d_model, template.self_attn.num_heads, template.linear1.out_features,
                template.dropout1.p, template.cross_band,
                rope=getattr(template.self_attn, "rope", False),
            )
            for _ in self.dec.layers
        ]
        self.dec = V5DecoderStack(layers, d_model, film_hidden)
        self.style_conditioner = StyleConditioner(d_model, self.style_dims, film_hidden)
        self.window_plan_head = WindowPlanHead(d_model, self.window_channels, self.window_bars)
        self.window_encoder = WindowPlanEncoder(
            d_model, self.window_channels, nhead=4, layers=window_layers,
            max_windows=self.max_windows, local_radius=window_local_radius,
        )

    def predict_window_plan(self, memory: torch.Tensor, bar_slots: list[int] | None = None,
                            n_windows: int | None = None, n_bars: int | None = None):
        if n_windows is None:
            n_windows = n_windows_for(bar_slots, n_bars or 1, self.window_bars)
        return self.window_plan_head(memory, bar_slots, n_windows, self.conv_stride)

    def plan_tokens(self, plan: torch.Tensor, plan_gain: float = 1.0,
                    plan_channel_gain=None) -> torch.Tensor:
        if plan_channel_gain is not None:
            gain = torch.as_tensor(plan_channel_gain, dtype=plan.dtype, device=plan.device)
            plan = plan * gain.view(1, 1, -1)
        if plan_gain != 1.0:
            plan = plan * float(plan_gain)
        return self.window_encoder(plan)

    def _style_embedding(self, style, style_mask, batch: int, device,
                         scale: float = 1.0) -> torch.Tensor:
        if style is None:
            return torch.zeros(batch, self.dec.film_in.net[0].in_features, device=device)
        if style.ndim == 1:
            style = style.unsqueeze(0)
        if style.shape[0] != batch:
            raise ValueError(f"style batch {style.shape[0]} does not match mel batch {batch}")
        style = style.to(device=device, dtype=torch.float32)
        if style_mask is not None:
            style_mask = style_mask.to(device=device)
        return self.style_conditioner(style, style_mask) * float(scale)

    def _window_embedding(self, style_embed: torch.Tensor, plan_tokens: torch.Tensor,
                          bar_coord: torch.Tensor) -> torch.Tensor:
        index = torch.div(bar_coord, self.window_bars, rounding_mode="floor")
        index = index.clamp(0, plan_tokens.shape[1] - 1)
        gather = index.unsqueeze(-1).expand(-1, -1, plan_tokens.shape[-1])
        windows = torch.gather(plan_tokens, 1, gather)
        return windows + style_embed.unsqueeze(1)

    def forward(self, mel, head_in, state_in, difficulty, memory=None, band=None, enc_band=None,
                meter=None, bar_slots=None, return_attn=False, style=None, style_mask=None,
                window_plan=None, plan_gain: float = 1.0, plan_channel_gain=None, n_windows=None,
                align_center=None, align_valid=None, align_sigma: float = 1.5, return_align=False,
                style_scale: float = 1.0,
                **kwargs):
        if memory is None:
            memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        if window_plan is None:
            window_plan = self.predict_window_plan(memory, bar_slots, n_windows=n_windows)
        plan_tokens = self.plan_tokens(window_plan, plan_gain, plan_channel_gain)
        style_embed = self._style_embedding(
            style, style_mask, mel.shape[0], mel.device, scale=style_scale,
        )
        batch, length = head_in.shape
        bar_coord, inbar_coord = self._infer_time(head_in)
        x = self._decoder_input(
            head_in, state_in, difficulty, torch.arange(length, device=head_in.device),
            bar_coord=bar_coord, inbar_coord=inbar_coord,
        )
        cond_seq = self._window_embedding(style_embed, plan_tokens, bar_coord)
        if band is None:
            causal = nn.Transformer.generate_square_subsequent_mask(length, device=x.device)
        elif self.attention == "banded":
            causal = BandSpec(kind="decoder", band=band, is_bar=head_in == HEAD_BAR)
        else:
            causal = banded_causal_mask(head_in, band)
        centers = self._band_centers(head_in, bar_slots, meter, memory.shape[1])
        x, align_loss = self.dec(
            x, memory, centers, tgt_mask=causal, cond_seq=cond_seq,
            align_center=align_center, align_valid=align_valid, align_sigma=align_sigma,
            return_align=True,
        )
        struct_logits, pos_logits = self._head_logits(x)
        state_logits = self._state_logits(x)
        if return_align or return_attn:
            return struct_logits, pos_logits, state_logits, align_loss
        return struct_logits, pos_logits, state_logits

    def _cached_logits(self, x, cond, cache, position, is_bar, band, center):
        x = self.dec.film_in(x, cond)
        for index, layer in enumerate(self.dec.layers):
            x = cache.step(index, layer, x, position, is_bar, band, center, cond)
        struct_logits, pos_logits = self._head_logits(x)
        state_logits = self._state_logits(x)
        return struct_logits, pos_logits, state_logits

    @torch.no_grad()
    def _generate_cached(self, mel, difficulty, *, bars, max_steps, meter, band, enc_band,
                         bar_slots=None, temperature=0.0, top_k=0, generator=None,
                         struct_log=None, pos_log=None, state_log=None, role_decode="marginal",
                         max_hold_beats=None, guard_report=None, window_plan=None,
                         plan_gain=1.0, plan_channel_gain=None, struct_bias=0.0,
                         style=None, style_mask=None, style_scale: float = 1.0,
                         cfg_scale: float = 1.0, **kwargs):
        self.eval()
        device = mel.device
        band = 10**9 if band is None else band
        memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        if window_plan is None:
            window_plan = self.predict_window_plan(memory, bar_slots)
        plan_tokens = self.plan_tokens(window_plan, plan_gain, plan_channel_gain)
        style_embed = self._style_embedding(
            style, style_mask, mel.shape[0], device, scale=style_scale,
        )
        # CFG should remove the *known* style values while keeping the same mask shape:
        # the unconditional branch is the learned all-unknown embedding, not a zero vector.
        if style is not None and cfg_scale != 1.0:
            blank_mask = (torch.zeros_like(style_mask) if style_mask is not None
                          else torch.zeros_like(style))
            uncond_style_embed = self._style_embedding(
                style, blank_mask, mel.shape[0], device, scale=style_scale,
            )
        else:
            uncond_style_embed = None
        bar_spans = list(bar_slots) if bar_slots else None
        prefix = self._slot_prefix(bar_spans, bars, meter)
        cache = V5DecoderKVCache(self.dec, memory)
        uncond_cache = (
            V5DecoderKVCache(self.dec, memory)
            if style is not None and cfg_scale != 1.0 else None
        )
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
            window = min(max(emitted - 1, 0) // self.window_bars, plan_tokens.shape[1] - 1)
            window_cond = plan_tokens[:, window].unsqueeze(1)
            cond = window_cond + style_embed.unsqueeze(1)
            # CFG here guides the style channel only; the window plan stays in both branches.
            uncond = window_cond if uncond_style_embed is None else (
                window_cond + uncond_style_embed.unsqueeze(1))
            is_bar = previous_head == HEAD_BAR
            center = torch.tensor(
                [[min(prev_slot // self.conv_stride, max(memory_len - 1, 0))]], device=device)
            struct_logits, pos_logits, state_logits = self._cached_logits(
                x, cond, cache, position, is_bar, band, center,
            )
            if uncond_cache is not None:
                struct_u, pos_u, state_u = self._cached_logits(
                    x, uncond, uncond_cache, position, is_bar, band, center,
                )
                struct_logits = struct_u + cfg_scale * (struct_logits - struct_u)
                pos_logits = pos_u + cfg_scale * (pos_logits - pos_u)
                state_logits = state_u + cfg_scale * (state_logits - state_u)
            struct_logits = self._bias_struct(struct_logits, struct_bias)
            nxt, best = self._pick(
                role_decode, struct_logits, pos_logits, state_logits, bar_spans, emitted, meter,
                used, last_pos, open_holds, temperature, top_k, generator, struct_log, pos_log,
                state_log,
            )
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
                    best, open_holds, slot, bar_index, last_pos, max_hold_beats, guard_report,
                )
                heads.append(nxt)
                states.append(best)
                prev_slot = slot
                for column, state in enumerate(best):
                    if state == HOLD_HEAD:
                        open_holds[column] = (slot, bar_index, last_pos)
                    elif state == HOLD_TAIL:
                        open_holds.pop(column, None)
        return heads, states

    @torch.no_grad()
    def _generate_uncached(self, mel, difficulty, *, bars, max_steps, meter, band, enc_band,
                           bar_slots=None, temperature=0.0, top_k=0, generator=None,
                           struct_log=None, pos_log=None, state_log=None,
                           role_decode="marginal", max_hold_beats=None, guard_report=None,
                           window_plan=None, plan_gain=1.0, plan_channel_gain=None,
                           struct_bias=0.0, style=None, style_mask=None,
                           style_scale: float = 1.0, **kwargs):
        self.eval()
        device = mel.device
        memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        if window_plan is None:
            window_plan = self.predict_window_plan(memory, bar_slots)
        style_embed = self._style_embedding(
            style, style_mask, mel.shape[0], device, scale=style_scale,
        )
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
            struct_logits, pos_logits, state_logits = self(
                mel, head_in, state_in, difficulty, memory=memory, band=band, meter=meter,
                bar_slots=bar_slots, window_plan=window_plan, plan_gain=plan_gain,
                plan_channel_gain=plan_channel_gain, style=style, style_mask=style_mask,
            )
            struct_logits = self._bias_struct(struct_logits, struct_bias)
            nxt, best = self._pick(
                role_decode, struct_logits, pos_logits, state_logits, bar_spans, emitted, meter,
                used, last_pos, open_holds, temperature, top_k, generator, struct_log, pos_log,
                state_log,
            )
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
                    best, open_holds, slot, bar_index, last_pos, max_hold_beats, guard_report,
                )
                heads.append(nxt)
                states.append(best)
                for column, state in enumerate(best):
                    if state == HOLD_HEAD:
                        open_holds[column] = (slot, bar_index, last_pos)
                    elif state == HOLD_TAIL:
                        open_holds.pop(column, None)
        return heads, states

    def generate(self, mel, difficulty, *, bars, max_steps=None, meter=4, band=None,
                 enc_band=None, bar_slots=None, temperature=0.0, top_k=0, seed=None,
                 use_cache=True, struct_weight=None, pos_weight=None, state_weight=None,
                 logit_adjust=False, role_decode="marginal", max_hold_beats=None,
                 guard_report=None, window_plan=None, plan_gain=1.0, plan_channel_gain=None,
                 struct_bias=0.0, style=None, style_mask=None, style_scale: float = 1.0,
                 cfg_scale: float = 1.0, **kwargs):
        if bars < 1:
            raise ValueError("bars must be >= 1")
        if self.rope and (band is None or enc_band is None):
            raise ValueError("RoPE models need banded masks: pass band and enc_band")
        if max_steps is None:
            max_steps = (sum(bar_slots) if bar_slots else bars * R * meter) + bars + 8
        row_cap = self.max_tokens if self.dec_pos is None else self.dec_pos.num_embeddings
        max_steps = min(max_steps, row_cap)
        generator = None
        if temperature and temperature > 0:
            generator = torch.Generator(device=mel.device)
            generator.manual_seed(0 if seed is None else int(seed))
        struct_log = pos_log = state_log = None
        if logit_adjust:
            if struct_weight is not None:
                struct_log = torch.log(struct_weight.clamp_min(1e-8))
            if pos_weight is not None:
                pos_log = torch.log(pos_weight.clamp_min(1e-8))
            if state_weight is not None:
                weight = (joint_class_weight(state_weight)
                          if self.state_head == "joint" else state_weight)
                state_log = torch.log(weight.clamp_min(1e-8))
        if role_decode not in ("marginal", "joint"):
            raise ValueError("role_decode must be 'marginal' or 'joint'")
        if not use_cache and cfg_scale != 1.0 and style is not None:
            raise ValueError("style CFG requires use_cache=True")
        decode = self._generate_cached if use_cache else self._generate_uncached
        return decode(
            mel, difficulty, bars=bars, max_steps=max_steps, meter=meter, band=band,
            enc_band=enc_band, bar_slots=bar_slots, temperature=temperature, top_k=top_k,
            generator=generator, struct_log=struct_log, pos_log=pos_log, state_log=state_log,
            role_decode=role_decode, max_hold_beats=max_hold_beats, guard_report=guard_report,
            window_plan=window_plan, plan_gain=plan_gain,
            plan_channel_gain=plan_channel_gain, struct_bias=struct_bias,
            style=style, style_mask=style_mask,
            style_scale=style_scale,
            cfg_scale=cfg_scale,
        )


def load_v2_backbone(model: V5Model, state: dict) -> dict:
    """Warm-start v5 encoder/decoder from a v2 checkpoint, reporting skipped/new keys."""
    return warm_start_state(model, state)

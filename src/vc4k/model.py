"""Our chart model: audio encoder + causal token decoder.

Stage 1 shape (ARCHITECTURE.md section 6): a multi-rate conv stem over the beat-aligned mel, a
small transformer encoder, and a causal transformer decoder with two output heads — a discrete
BAR/POS head and four per-key state heads.

Self-attention is **banded and sparse** by default (see attention.py): only the keys the mask
allows are scored, so whole-song training costs O(T * (band + bars)) instead of O(T^2). The same
module falls back to the dense tensor masks when --attention dense is selected, which keeps a
reference path for equivalence tests. Greedy decode uses the incremental KV cache.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import (
    BandSpec,
    BandedDecoderLayer,
    BandedEncoderLayer,
    DecoderStack,
    EncoderStack,
    _attend,
    _project,
    _with_heads,
)
from .tokenizer import (
    COLUMNS,
    HEAD_BAR,
    HEAD_POS_BASE,
    HOLD_BODY,
    HOLD_HEAD,
    HOLD_TAIL,
    NONE,
    R,
    TAP,
)

logger = logging.getLogger(__name__)

STATE_CLASSES = 5
# A joint state head predicts the four column states in one 5^4-way softmax, so sampling draws the
# chord shape from the joint instead of the product of the four per-column marginals -- the
# independent head's failure mode (nearly uniform chord shapes at temperature; STYLE-AUDIT.md 2).
STATE_JOINT = STATE_CLASSES ** COLUMNS
MAX_METER = 16
MAX_POS = R * MAX_METER


def joint_state_index(states) -> int:
    """(s0, s1, s2, s3) -> joint class id (row-major over the columns)."""
    index = 0
    for state in states:
        index = index * STATE_CLASSES + int(state)
    return index


def joint_state_tuple(index: int) -> list:
    """Inverse of joint_state_index."""
    states = [0] * COLUMNS
    for column in range(COLUMNS - 1, -1, -1):
        states[column] = index % STATE_CLASSES
        index //= STATE_CLASSES
    return states


def joint_state_index_tensor(states: torch.Tensor) -> torch.Tensor:
    """[N, COLUMNS] long states -> [N] joint class ids (vectorised)."""
    index = torch.zeros(states.shape[0], dtype=torch.long, device=states.device)
    for column in range(COLUMNS):
        index = index * STATE_CLASSES + states[:, column].long()
    return index


def joint_class_weight(weight: torch.Tensor) -> torch.Tensor:
    """Expand a [STATE_CLASSES] per-class weight to the [STATE_JOINT] joint classes.

    A per-(column,state) prior becomes a product over columns, so subtracting its log adjusts the
    joint logits exactly as the per-column adjustment did for the independent head.
    """
    columns = weight.view(1, STATE_CLASSES).expand(COLUMNS, STATE_CLASSES)
    out = torch.ones(STATE_JOINT, device=weight.device, dtype=weight.dtype)
    for index in range(STATE_JOINT):
        states = joint_state_tuple(index)
        for column in range(COLUMNS):
            out[index] = out[index] * columns[column, states[column]]
    return out


def init_joint_head_from_independent(model, state) -> None:
    """Warm-start a joint state head from an independent one as the product distribution.

    softmax over Z[(s0,s1,s2,s3)] = sum_c z[c, s_c] factorises exactly into the product of the four
    per-column softmaxes, so the joint model starts from the same row distribution the independent
    checkpoint had; training can then only improve it by learning the true correlations.
    """
    if model.state_head != "joint" or "state_out.weight" not in state:
        raise ValueError("needs a joint model and a checkpoint with a state_out head")
    weight = state["state_out.weight"]           # [COLUMNS * STATE_CLASSES, d_model]
    bias = state["state_out.bias"]
    joint_weight = torch.empty(STATE_JOINT, weight.shape[1], dtype=weight.dtype)
    joint_bias = torch.empty(STATE_JOINT, dtype=bias.dtype)
    for index in range(STATE_JOINT):
        states = joint_state_tuple(index)
        joint_weight[index] = sum(weight[c * STATE_CLASSES + states[c]] for c in range(COLUMNS))
        joint_bias[index] = sum(bias[c * STATE_CLASSES + states[c]] for c in range(COLUMNS))
    with torch.no_grad():
        model.state_joint_out.weight.copy_(joint_weight)
        model.state_joint_out.bias.copy_(joint_bias)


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


def bar_token_offsets(bar_slots: list[int], conv_stride: int) -> list[int]:
    """Audio-token offset of every bar boundary, in the same rounding as bar_slot_spans.

    offsets[i] is the first audio token of bar i; offsets[-1] is the total token count the spans
    imply. The encoder's mean-pooled bar summaries use the same arithmetic, so the plan windows
    and the band centres agree under meter changes and truncated bars (ISSUE-RECORD ISS-03).
    """
    offsets = [0]
    for slots in bar_slots:
        offsets.append(offsets[-1] + max(int(slots) // conv_stride, 0))
    return offsets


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


def load_state(model, state, *, allow_state_head: bool = False,
               allow_plan_migration: bool = False) -> None:
    """Load a checkpoint state dict, tolerating known cross-version differences.

    Checkpoints written before the aux head existed have no bar_count_out weights. That head is only
    used by the training loss (and only when aux_weight > 0), so its absence is safe. With
    allow_state_head a state head of the other kind is also skipped, which the --init-from path uses
    before converting the weights. With allow_plan_migration the old logit-bias checkpoint can seed
    the new plan-embedding model: plan_proj is new (kept at its non-zero init) and plan_bias_scale is
    the removed old path. Any other missing/unexpected key raises.
    """
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {"bar_count_out.weight", "bar_count_out.bias"}
    allowed_unexpected = set()
    # The MSD auxiliary head is a training-only addition. Old checkpoints do not have it, and a
    # model built without it must still load a checkpoint that does.
    allowed_missing |= {k for k in model.state_dict() if k.startswith("msd_out.")}
    allowed_unexpected |= {k for k in state if k.startswith("msd_out.")}
    if allow_state_head:
        allowed_missing |= {"state_out.weight", "state_out.bias",
                            "state_joint_out.weight", "state_joint_out.bias"}
        allowed_unexpected |= allowed_missing
    if allow_plan_migration:
        allowed_missing |= {"plan_proj.weight", "plan_proj.bias"}
        allowed_unexpected.add("plan_bias_scale")
    leftover = sorted(set(missing) - allowed_missing)
    extra = sorted(set(unexpected) - allowed_unexpected)
    if leftover or extra:
        raise RuntimeError(
            "checkpoint does not match the model: missing={} unexpected={}".format(
                leftover, extra
            )
        )


def warm_start_state(model, state, *, skip_prefixes=("enc_pos.", "dec_pos.")) -> dict:
    """Load every tensor whose name and shape still match, and report what was left out.

    Used when the architecture changed on purpose (RoPE removed the position tables, depth grew):
    the shared stem, embeddings, early layers and heads are copied; anything missing or reshaped is
    reported so the caller can initialise it deliberately instead of silently keeping random values.
    """
    own = model.state_dict()
    loaded, skipped = [], []
    for key, value in state.items():
        if key.startswith(tuple(skip_prefixes)):
            skipped.append(key)
            continue
        target = own.get(key)
        if target is None or target.shape != value.shape:
            skipped.append(key)
            continue
        own[key] = value
        loaded.append(key)
    model.load_state_dict(own)
    new = sorted(set(own) - set(state))
    return {"loaded": len(loaded), "skipped": sorted(skipped), "new": new}


def stack_depth(state: dict, prefix: str) -> int:
    """Number of layers present under an encoder or decoder stack in a checkpoint state dict."""
    depths = {
        int(key.split(".")[2])
        for key in state
        if key.startswith(prefix + ".layers.") and key.split(".")[2].isdigit()
    }
    return 0 if not depths else max(depths) + 1


def zero_init_layers(stack, start: int) -> None:
    """Make the newly added layers identity blocks: x + 0 for every residual branch."""
    for layer in list(stack.layers)[start:]:
        projections = [layer.self_attn.out_proj, layer.linear2]
        if hasattr(layer, "multihead_attn"):
            projections.append(layer.multihead_attn.out_proj)
        for projection in projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)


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
        attention: str = "banded",
        max_pos: int = MAX_POS,
        max_bars: int = 1024,
        max_audio_tokens: int = 16384,
        max_tokens: int = 16384,
        difficulty_in_decoder: bool = True,
        head_mode: str = "factored",
        state_head: str = "independent",
        use_summaries: bool = True,
        time_embed: bool = False,
        rope: bool = False,
        plan_window_bars: int = 0,
        plan_global_context: bool = False,
        msd_dim: int = 0,
    ):
        super().__init__()
        if attention not in ("banded", "dense"):
            raise ValueError("attention must be 'banded' or 'dense'")
        self.attention = attention
        self.model_version = "v1"
        self.max_pos = max_pos
        # RoPE replaces the two learned absolute position tables (context-length free, ~8.4M fewer
        # parameters). The musical coordinate embeddings (bar_pos, dec_bar_pos, dec_inbar_pos)
        # stay, because the decoder still needs to know where it is in the song.
        self.rope = bool(rope)
        self.max_audio_tokens = int(max_audio_tokens)
        self.max_tokens = int(max_tokens)
        head_vocab = HEAD_POS_BASE + max_pos
        self.head_vocab = head_vocab
        self.stem = ConvStem(n_mels, d_model, conv_stride, strides=stem_strides)
        self.conv_stride = self.stem.total_stride
        self.enc_pos = None if self.rope else nn.Embedding(max_audio_tokens, d_model)
        self.bar_pos = nn.Embedding(max_bars, d_model)
        self.enc = EncoderStack(
            [BandedEncoderLayer(d_model, nhead, d_model * 4, dropout, rope=self.rope)
             for _ in range(enc_layers)]
        )
        self.head_emb = nn.Embedding(head_vocab, d_model)
        self.state_emb = nn.Embedding(STATE_CLASSES, d_model)
        # The previous row's four per-key states must keep their column identity: summing a single
        # shared embedding over the columns makes [tap,none,none,none] and [none,none,none,tap]
        # identical, which hides exactly the stream/jack/column information the decoder needs.
        self.state_proj = nn.Linear(COLUMNS * d_model, d_model)
        self.dec_pos = None if self.rope else nn.Embedding(max_tokens, d_model)
        # Absolute musical position of the decoder query (ISSUE-RECORD ISS-27). dec_pos only counts
        # output rows, which is a poor proxy for where the chart is: the number of rows per bar
        # varies, so the query has no coordinate to match against the audio tokens' enc_pos. These
        # two tables give it the bar index and the in-bar subdivision directly. In-bar index max_pos
        # is reserved for a BAR row. Off by default so pre-ISS-27 checkpoints still load; the next
        # full run turns it on.
        self.use_summaries = bool(use_summaries)
        self.time_embed = time_embed
        if time_embed:
            self.dec_bar_pos = nn.Embedding(max_bars, d_model)
            self.dec_inbar_pos = nn.Embedding(max_pos + 1, d_model)
        self.diff = nn.Linear(1, d_model)
        # Windowed plan profile (v4a): one (rows/bar, events/row, hold fraction) vector per 8-bar
        # window, predicted from pooled encoder memory. The plan reaches the decoder by adding a
        # projected per-window vector to every decoder input row in that window. The projection is
        # deliberately non-zero: a zero path (v4a's hidden injection) never earned gradient.
        self.plan_window_bars = int(plan_window_bars)
        self.plan_global_context = bool(plan_global_context)
        if self.plan_window_bars > 0 and state_head != "joint":
            raise ValueError("the plan head requires the joint state head")
        if self.plan_window_bars > 0:
            # v4a.4: concatenating a whole-song pooled vector to each window gives the head the
            # context it needs to set the absolute level consistently across the song. Off by
            # default so v4a/v4a.1 checkpoints keep their input width.
            plan_in = d_model * 2 if self.plan_global_context else d_model
            self.plan_out = nn.Sequential(
                nn.Linear(plan_in, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 3)
            )
            self.plan_proj = nn.Linear(3, d_model)
            nn.init.xavier_uniform_(self.plan_proj.weight)
            nn.init.zeros_(self.plan_proj.bias)
            # Masks over the 625 joint states for the realised-event moment matching loss:
            # press/release events (tap + head + tail; HOLD_BODY excluded).
            states = [joint_state_tuple(index) for index in range(STATE_JOINT)]
            events = [sum(1 for state in row if state in (TAP, HOLD_HEAD, HOLD_TAIL))
                      for row in states]
            self.register_buffer("plan_state_events", torch.tensor(events, dtype=torch.float32),
                                 persistent=False)
        self.dec = DecoderStack(
            [BandedDecoderLayer(d_model, nhead, d_model * 4, dropout, rope=self.rope)
             for _ in range(dec_layers)]
        )
        # Output head. Factored mode (default) splits the structural decision from the position
        # decision so the class-weighted position objective cannot drown the one BAR class
        # (ISSUE-RECORD ISS-08). Single mode is the pre-factoring architecture - one 769-way joint
        # softmax - kept so old checkpoints load and so the head itself can be ablated.
        if head_mode not in ("factored", "single"):
            raise ValueError("head_mode must be 'factored' or 'single'")
        self.head_mode = head_mode
        if head_mode == "single":
            self.head_out = nn.Linear(d_model, head_vocab)
        else:
            self.struct_out = nn.Linear(d_model, 2)
            self.pos_out = nn.Linear(d_model, max_pos)
        # State head. "independent" is the historic four 5-way softmaxes; "joint" is one
        # 5^4-way softmax over the four column states, so sampling keeps their correlation.
        if state_head not in ("independent", "joint"):
            raise ValueError("state_head must be 'independent' or 'joint'")
        self.state_head = state_head
        if state_head == "joint":
            self.state_joint_out = nn.Linear(d_model, STATE_JOINT)
        else:
            self.state_out = nn.Linear(d_model, COLUMNS * STATE_CLASSES)
        # Auxiliary head: predict log1p(notes in bar) from the bar summary (before bar_pos is
        # added, so it cannot read the bar index instead of the audio). This forces the encoder
        # to represent *where the music is active*, which cross-attention can then use.
        self.bar_count_out = nn.Linear(d_model, 1)
        # Optional Etterna-MSD auxiliary head. It reads pooled encoder memory and is only used
        # by the training loss; generation never evaluates it. msd_dim=0 keeps every pre-MSD
        # checkpoint byte-compatible.
        self.msd_dim = int(msd_dim)
        if self.msd_dim:
            self.msd_out = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, self.msd_dim),
            )
        self.difficulty_in_decoder = difficulty_in_decoder

    def predict_msd(self, memory: torch.Tensor) -> torch.Tensor:
        """Predict the chart-level Etterna MSD vector from pooled encoder memory."""
        if not self.msd_dim:
            raise RuntimeError("predict_msd called on a model without an MSD head")
        return self.msd_out(memory.mean(dim=1))

    def _state_input(self, state_in: torch.Tensor) -> torch.Tensor:
        """Column-resolved embedding of a row's four key states.

        state_in is [batch, length, COLUMNS]; the per-column embeddings are concatenated (so the
        columns stay distinguishable) and projected back to d_model.
        """
        parts = [self.state_emb(state_in[..., column]) for column in range(COLUMNS)]
        return self.state_proj(torch.cat(parts, dim=-1))

    def predict_plan(self, memory: torch.Tensor, bar_slots: list[int] | None):
        """Predict the windowed plan profile from the encoder memory.

        memory is [batch, tokens, d]; the window's token span comes from bar_slot_spans, so it
        matches the encoder's own bar boundaries. Returns [batch, n_windows, 3], or None when the
        head is off / there are no bar spans. An empty window (a bar shorter than one stem token)
        repeats the previous window rather than dividing by zero; window 0 falls back to zeros.
        """
        if self.plan_window_bars <= 0 or not bar_slots:
            return None
        offsets = bar_token_offsets(bar_slots, self.conv_stride)
        total = memory.shape[1]
        pooled = []
        for start in range(0, len(bar_slots), self.plan_window_bars):
            end = min(start + self.plan_window_bars, len(bar_slots))
            low = min(offsets[start], total)
            high = min(offsets[end], total)
            if high > low:
                pooled.append(memory[:, low:high].mean(dim=1))
            elif pooled:
                pooled.append(pooled[-1])
            else:
                pooled.append(memory.new_zeros((memory.shape[0], memory.shape[-1])))
        windows = torch.stack(pooled, dim=1)
        if self.plan_global_context:
            context = memory.mean(dim=1, keepdim=True).expand(
                -1, windows.shape[1], -1)
            windows = torch.cat([windows, context], dim=-1)
        return self.plan_out(windows)

    def _add_plan_embedding(self, x, plan, bar_coord, plan_gain: float = 1.0,
                            plan_channel_gain=None):
        """Add the projected plan to every decoder input row in its 8-bar window.

        The plan is a per-window control signal, not a per-row output offset: it enters the decoder
        hidden state so the row and state decisions can use it jointly with audio and prefix. A
        no-op when there is no plan or no bar coordinate.

        plan_gain scales the projected plan without changing the plan head. 1.0 is the trained
        signal; >1 is the diagnostic for whether the decoder is under-weighting an accurate plan.
        plan_channel_gain is an optional (rows, cells, hold) multiplier applied to the plan before
        the projection, so rows can be amplified without raising the cells target.
        """
        if plan is None or self.plan_window_bars <= 0 or bar_coord is None:
            return x
        if plan_channel_gain is not None:
            gain = torch.as_tensor(plan_channel_gain, dtype=plan.dtype, device=plan.device)
            if gain.numel() != plan.shape[-1]:
                raise ValueError("plan_channel_gain must have one value per plan channel")
            plan = plan * gain.view(1, 1, -1)
        window = (bar_coord // self.plan_window_bars).clamp(max=plan.shape[1] - 1)
        projected = self.plan_proj(plan)
        if plan_gain != 1.0:
            projected = projected * float(plan_gain)
        index = window.unsqueeze(-1).expand(-1, -1, projected.shape[-1])
        return x + projected.gather(1, index)

    @staticmethod
    def _bias_struct(struct_logits, struct_bias):
        """Add a constant to the POS logit during decoding (diagnostic count control).

        Positive shifts the BAR-vs-POS margin toward POS, so the decoder emits more rows (and
        therefore more notes); negative emits fewer. Only generate paths call this.
        """
        if not struct_bias:
            return struct_logits
        shift = torch.tensor([0.0, float(struct_bias)], device=struct_logits.device,
                             dtype=struct_logits.dtype)
        return struct_logits + shift

    def _decoder_input(self, head, state, difficulty, position, bar_coord=None, inbar_coord=None):
        """Embed one decoder input step, shared by forward() and the cached decode.

        The cached loop builds its input tensor one step at a time while forward() takes the
        whole prefix, so the terms must be added in exactly one place or the two paths drift
        apart. They did: the cached path kept the decoder-side difficulty bias after it became
        optional, which decoded every encoder-only checkpoint out of distribution
        (ISSUE-RECORD ISS-22).
        """
        x = self.head_emb(head) + self._state_input(state)
        if self.dec_pos is not None:
            x = x + self.dec_pos(position)
        if self.time_embed:
            if bar_coord is None or inbar_coord is None:
                bar_coord, inbar_coord = self._infer_time(head)
            x = x + self.dec_bar_pos(bar_coord) + self.dec_inbar_pos(inbar_coord)
        if self.difficulty_in_decoder:
            x = x + self.diff(difficulty).unsqueeze(1)
        return x

    def _infer_time(self, head: torch.Tensor):
        """Absolute (bar, in-bar) coordinates of a head-token sequence, derived from the BARs.

        The leading token is always a BAR, so the bar of row t is the number of BAR tokens at or
        before it minus one. POS rows use their in-bar subdivision; BAR rows take the reserved
        index ``max_pos``. Works for a whole prefix or a single cached step.
        """
        is_bar = head == HEAD_BAR
        bar = (torch.cumsum(is_bar.long(), dim=-1) - 1).clamp_(
            0, self.bar_pos.num_embeddings - 1
        )
        pos = (head - HEAD_POS_BASE).clamp_(0, self.max_pos)
        inbar = torch.where(is_bar, torch.full_like(pos, self.max_pos), pos)
        return bar, inbar

    def encode(
        self,
        mel: torch.Tensor,
        difficulty: torch.Tensor,
        enc_band: int | None = None,
        meter: int | None = None,
        bar_slots: list[int] | None = None,
        return_bar_summaries: bool = False,
    ) -> torch.Tensor:
        if self.rope and not enc_band:
            raise ValueError(
                "RoPE models need enc_band: the dense encoder mask cannot carry rotations"
            )
        x = self.stem(mel)
        frames = x.shape[1]
        if self.enc_pos is not None:
            x = x + self.enc_pos(torch.arange(frames, device=x.device))
        x = x + self.diff(difficulty).unsqueeze(1)

        # Local band + one global summary token per bar. bar_slots gives each bar's mel slots
        # (R * meter), so meter changes work; without it we assume one constant meter.
        if self.use_summaries and enc_band is not None and (bar_slots or meter):
            if bar_slots:
                # A bar shorter than one stem token would mean-pool an empty slice -> NaN, so drop
                # those bars instead of letting a NaN reach the encoder.
                counts = [
                    slots // self.conv_stride
                    for slots in bar_slots
                    if slots // self.conv_stride > 0
                ]
            else:
                tokens_per_bar = (R * meter) // self.conv_stride
                counts = [tokens_per_bar] * (frames // tokens_per_bar)
            # The crop length is round(end * R) - round(start * R), which can be a frame or two
            # short of sum(bar_slots) because each boundary rounds independently. Clip the tail to
            # the frames that actually exist rather than dropping *every* summary (which used to
            # happen for ~8% of charts and removed the decoder's long-range anchor).
            kept: list[int] = []
            used = 0
            for count in counts:
                take = min(count, frames - used)
                if take <= 0:
                    break
                kept.append(take)
                used += take
            n_bars = len(kept)
            total = used
            if n_bars >= 1:
                audio = x[:, :total]
                summaries = []
                offset = 0
                for count in kept:
                    summaries.append(audio[:, offset : offset + count].mean(dim=1))
                    offset += count
                summaries = torch.stack(summaries, dim=1)
                raw_summaries = summaries          # before bar_pos: the aux target's input
                bar_ids = torch.arange(n_bars, device=x.device).clamp(
                    max=self.bar_pos.num_embeddings - 1
                )
                summaries = summaries + self.bar_pos(bar_ids)
                x = torch.cat([audio, summaries], dim=1)
                if self.attention == "banded":
                    mask = BandSpec(kind="encoder", band=enc_band, audio_len=total, n_bars=n_bars)
                else:
                    mask = encoder_mask_with_summaries(total, n_bars, enc_band, x.device)
                memory = self.enc(x, mask=mask)
                if return_bar_summaries:
                    return memory, raw_summaries
                return memory

        if enc_band:
            if self.attention == "banded":
                mask = BandSpec(kind="encoder", band=enc_band, audio_len=frames, n_bars=0)
            else:
                mask = banded_encoder_mask(frames, enc_band, x.device)
        else:
            mask = None
        memory = self.enc(x, mask=mask)
        if return_bar_summaries:
            return memory, None
        return memory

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
        return_attn: bool = False,
        plan: torch.Tensor | None = None,
        plan_gain: float = 1.0,
        plan_channel_gain=None,
    ):
        if self.rope and band is None:
            raise ValueError(
                "RoPE models need band: the dense decoder mask cannot carry rotations"
            )
        if memory is None:
            memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        if plan is None and self.plan_window_bars > 0:
            plan = self.predict_plan(memory, bar_slots)
        batch, length = head_in.shape
        # The plan embedding is indexed by bar coordinate even when the model has no time
        # embeddings: deriving the coordinate only for time_embed would silently drop the plan in
        # teacher-forced training while the cached decode path still applied it.
        if self.time_embed or (self.plan_window_bars > 0 and plan is not None):
            bar_coord, inbar_coord = self._infer_time(head_in)
        else:
            bar_coord = inbar_coord = None
        x = self._decoder_input(
            head_in, state_in, difficulty, torch.arange(length, device=head_in.device),
            bar_coord=bar_coord, inbar_coord=inbar_coord
        )
        x = self._add_plan_embedding(
            x, plan, bar_coord, plan_gain=plan_gain, plan_channel_gain=plan_channel_gain)
        if band is None:
            causal = nn.Transformer.generate_square_subsequent_mask(length, device=x.device)
        elif self.attention == "banded":
            causal = BandSpec(kind="decoder", band=band, is_bar=head_in == HEAD_BAR)
        else:
            causal = banded_causal_mask(head_in, band)
        if return_attn:
            x, attn = self.dec(x, memory, tgt_mask=causal, return_attn=True)
        else:
            x = self.dec(x, memory, tgt_mask=causal)
            attn = None
        struct_logits, pos_logits = self._head_logits(x)
        state_logits = self._state_logits(x)
        if return_attn:
            return struct_logits, pos_logits, state_logits, attn
        return struct_logits, pos_logits, state_logits

    def _head_logits(self, x: torch.Tensor):
        """(structural, position) logits for decoder hidden states.

        Factored mode returns the two heads directly. Single mode *derives* them from the one joint
        head: struct = [joint[BAR], logsumexp(joint[POS...])] and pos = joint[POS...]. The derivation
        is exact - head_log_probs rebuilds the same joint log-probabilities, and the factored loss
        (structural CE + position CE on POS rows) equals the joint 769-way CE term for term.
        """
        if self.head_mode == "single":
            joint = self.head_out(x)
            struct = torch.stack(
                [joint[..., 0], torch.logsumexp(joint[..., 1:], dim=-1)], dim=-1
            )
            return struct, joint[..., 1:]
        return self.struct_out(x), self.pos_out(x)

    def _state_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Per-key state logits.

        Independent head: [batch, length, COLUMNS, STATE_CLASSES]. Joint head:
        [batch, length, STATE_JOINT], a single softmax over the four column states together.
        """
        if self.state_head == "joint":
            return self.state_joint_out(x)
        return self.state_out(x).view(*x.shape[:2], COLUMNS, STATE_CLASSES)

    def state_marginal_logits(self, joint_logits: torch.Tensor) -> torch.Tensor:
        """Per-column log-marginals of a joint head, shaped [..., COLUMNS, STATE_CLASSES].

        The auxiliary state losses (chord count, jack, hold tail) work on per-column distributions;
        log-softmax over these log-marginals recovers the true marginals of the joint.
        """
        probs = torch.softmax(joint_logits.float(), dim=-1).view(
            *joint_logits.shape[:-1], STATE_CLASSES, STATE_CLASSES, STATE_CLASSES, STATE_CLASSES
        )
        marginals = torch.stack([
            probs.sum(dim=(-3, -2, -1)),
            probs.sum(dim=(-4, -2, -1)),
            probs.sum(dim=(-4, -3, -1)),
            probs.sum(dim=(-4, -3, -2)),
        ], dim=-2)
        return torch.log(marginals.clamp_min(1e-9))

    @staticmethod
    def _joint_legal(open_holds, device) -> torch.Tensor:
        """[STATE_JOINT] bool: legal joint states for a POS row given the currently open holds.

        Each open column may only continue (HOLD_BODY/HOLD_TAIL) and each closed column may only
        start (NONE/TAP/HOLD_HEAD); the all-NONE state is illegal because a POS row must carry at
        least one note (matching the independent head's post-hoc fix).
        """
        col_ok = torch.ones(COLUMNS, STATE_CLASSES, dtype=torch.bool, device=device)
        for column in range(COLUMNS):
            if column in open_holds:
                col_ok[column, NONE] = False
                col_ok[column, TAP] = False
                col_ok[column, HOLD_HEAD] = False
            else:
                col_ok[column, HOLD_BODY] = False
                col_ok[column, HOLD_TAIL] = False
        legal = (col_ok[0].view(STATE_CLASSES, 1, 1, 1)
                 & col_ok[1].view(1, STATE_CLASSES, 1, 1)
                 & col_ok[2].view(1, 1, STATE_CLASSES, 1)
                 & col_ok[3].view(1, 1, 1, STATE_CLASSES)).reshape(STATE_JOINT)
        legal[0] = False
        return legal

    @staticmethod
    def head_factors(struct_logits, pos_logits, struct_log=None, pos_log=None):
        """Normalised log-factors (log p(s), log p(p)) of the factored head.

        struct_log / pos_log apply inference-time logit adjustment (subtract log w) to each factor
        separately. That separation is the point: the position weights never touch the structural
        decision, so a balanced position objective cannot make the model under-advance (ISS-08).
        """
        if struct_log is not None:
            struct_logits = struct_logits - struct_log
        if pos_log is not None:
            pos_logits = pos_logits - pos_log
        return F.log_softmax(struct_logits, dim=-1), F.log_softmax(pos_logits, dim=-1)

    @classmethod
    def head_log_probs(cls, struct_logits, pos_logits, struct_log=None, pos_log=None):
        """Joint log p over [BAR, POS_0, ..., POS_{max_pos-1}] from the factored head.

        log p(BAR)   = log p(s=BAR)
        log p(POS_p) = log p(s=POS) + log p(p)

        Used by the joint decode and the diagnostics. _pick_next_marginal works from the factors
        directly, because the role decision must marginalise the position out rather than maximise
        over it: a joint argmax is biased against the 768-way POS factor.
        """
        struct, pos = cls.head_factors(struct_logits, pos_logits, struct_log, pos_log)
        return torch.cat([struct[..., 0:1], struct[..., 1:2] + pos], dim=-1)

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k: int, generator) -> int:
        """Draw one index from softmax(logits / temperature), optionally restricted to top-k."""
        scores = logits / temperature
        if top_k and top_k > 0:
            k = min(top_k, scores.numel())
            threshold = scores.topk(k).values[..., -1]
            scores = torch.where(
                scores < threshold, torch.full_like(scores, float("-inf")), scores
            )
        probabilities = torch.softmax(scores, dim=-1)
        total = float(probabilities.sum())
        if not (total > 0.0) or total != total:  # all-masked or NaN -> fall back to argmax
            return int(torch.argmax(logits))
        return int(torch.multinomial(probabilities, 1, generator=generator).squeeze(-1))

    @staticmethod
    def _max_pos_for_bar(bar_spans, bars: int, default: int) -> int:
        """Largest legal `pos` in the bar currently being written, for the POS mask.

        ``bars`` is 1-based (it starts at 1 for the leading BAR), so the current bar index is
        ``bars - 1``. The span (mel slots, 1:1 with the tokenizer positions) is the bar's real
        length: a mid-chart timing point can truncate a bar below ``R * meter``, and masking by the
        nominal meter would let a row decode into the next bar. ``default`` is ``R * meter`` when
        the caller passed no spans.
        """
        if not bar_spans:
            return default
        return max(0, bar_spans[min(max(bars - 1, 0), len(bar_spans) - 1)])

    @staticmethod
    def _slot_prefix(bar_spans, bars: int, meter: int):
        """Prefix sums of the per-bar slot counts, or None for the nominal R*meter grid.

        The hold guard measures a hold's length in grid slots; the prefix maps a (bar, pos)
        pair to an absolute slot so the length is independent of bar boundaries and of any bar
        that a mid-chart timing point truncated below R*meter.
        """
        if not bar_spans:
            return None
        prefix = [0]
        for span in bar_spans:
            prefix.append(prefix[-1] + int(span))
        # A degenerate zero-length trailing span would make the extension loop spin forever.
        last = int(bar_spans[-1]) or (R * meter)
        while len(prefix) <= bars:
            prefix.append(prefix[-1] + last)
        return prefix

    @staticmethod
    def _abs_slot(prefix, bar_spans, bar_index: int, pos: int, meter: int) -> int:
        """Absolute grid slot of (bar_index, pos) on the 1/R-beat grid."""
        if prefix is None:
            return bar_index * (R * meter) + pos
        if bar_index < len(prefix):
            return prefix[bar_index] + pos
        last = int(bar_spans[-1]) if bar_spans else R * meter
        return prefix[-1] + (bar_index - (len(prefix) - 1)) * last + pos

    def _apply_hold_guard(
        self,
        best,
        open_holds,
        slot: int,
        bar_index: int,
        pos: int,
        max_hold_beats,
        guard_report=None,
    ):
        """Force HOLD_TAIL on any hold that has run longer than max_hold_beats.

        A decoder that never emits HOLD_TAIL leaves the head open; decode_notes then closes it at
        the chart's last row, producing an abandoned hold that can span the whole song. The guard
        closes such a hold on the first row at or beyond the limit and warns, so the correction is
        never silent. max_hold_beats=None disables it (the historical behaviour).
        """
        if max_hold_beats is None or not open_holds:
            return best
        limit = float(max_hold_beats) * R
        for column in list(open_holds):
            start_slot, start_bar, start_pos = open_holds[column]
            length = slot - start_slot
            if length <= limit:
                continue
            best[column] = HOLD_TAIL
            beats = length / R
            logger.warning(
                "hold guard: column %d hold is %.1f beats (> %.1f) at bar %d pos %d "
                "(started bar %d pos %d); forcing HOLD_TAIL",
                column, beats, max_hold_beats, bar_index, pos, start_bar, start_pos,
            )
            if guard_report is not None:
                guard_report.append({
                    "column": column,
                    "start_bar": start_bar,
                    "start_pos": start_pos,
                    "end_bar": bar_index,
                    "end_pos": pos,
                    "beats": beats,
                })
        return best

    def _pick_next(
        self,
        head_logits,
        state_logits,
        max_pos: int,
        used_positions=None,
        last_pos: int = -1,
        open_holds=(),
        temperature: float = 0.0,
        top_k: int = 0,
        generator=None,
        head_log=None,
        state_log=None,
        bar_gate_pos: int = 0,
    ):
        """Next token and its per-key states from the last row's logits.

        Everything illegal is masked at sampling time instead of being repaired afterwards:

        - max_pos drops POS tokens past the current bar's real span, so a truncated bar cannot
          emit a row that decodes into the next one;
        - last_pos drops positions at or before the last row of this bar. Training rows are
          strictly increasing, so replaying a slot or going backwards is out of distribution; a
          backwards row is what let a hold head be followed by an earlier tail, producing an
          overlapping object;
        - used_positions is a second, independent guarantee that a slot never repeats, so the
          fixed-length decode terminates even if last_pos is not maintained;
        - open_holds (columns currently inside a hold) forbids TAP and HOLD_HEAD on those columns,
          and forbids HOLD_BODY/HOLD_TAIL elsewhere, so a tap can never land inside a hold and a
          hold body/tail can never appear without a head.

        temperature > 0 samples instead of taking the argmax: the chart target is multimodal (many
        valid charts per audio), so per-step argmax follows the marginal and collapses onto the
        coarse grid.
        """
        sampling = bool(temperature and temperature > 0)
        logits = head_logits[0, -1].clone()
        if head_log is not None:
            # Logit adjustment: weighted training converges to P(y|x)*w_y, so subtracting log w
            # recovers P(y|x) for unbiased sampling (docs/ISSUE-RECORD.md, appendix).
            logits = logits - head_log
        logits[HEAD_POS_BASE + max_pos :] = float("-inf")
        if last_pos >= 0:
            logits[HEAD_POS_BASE : HEAD_POS_BASE + last_pos + 1] = float("-inf")
        if used_positions:
            used = torch.tensor(sorted(used_positions), device=logits.device) + HEAD_POS_BASE
            logits[used] = float("-inf")
        nxt = (
            self._sample(logits, temperature, top_k, generator)
            if sampling
            else int(torch.argmax(logits))
        )
        if nxt == HEAD_BAR and bar_gate_pos > 0:
            # A bar that already has rows but is about to close before the gate is the
            # inference-time "early BAR" failure: it leaves the rest of the bar empty. Only
            # intervene when the normal draw actually selected BAR. Mask BAR but keep every
            # still-legal POS position, so the model continues the bar's own rhythm from the
            # last row instead of jumping to the midpoint and leaving a hole. The gate stays
            # active on later steps until the bar passes the gate.
            tail = torch.arange(logits.numel(), device=logits.device)
            legal_pos = (tail >= HEAD_POS_BASE) & (tail < HEAD_POS_BASE + max_pos)
            if used_positions:
                used_tokens = torch.tensor(
                    [HEAD_POS_BASE + int(p) for p in used_positions], device=logits.device)
                legal_pos &= ~torch.isin(tail, used_tokens)
            if bool(legal_pos.any()):
                gated = logits.clone()
                gated[HEAD_BAR] = float("-inf")
                logits = gated
                nxt = (
                    self._sample(logits, temperature, top_k, generator)
                    if sampling
                    else int(torch.argmax(logits))
                )
        if nxt == HEAD_BAR:
            return nxt, [0] * COLUMNS
        return nxt, self._pick_states(
            state_logits, open_holds, sampling, temperature, top_k, generator, state_log
        )

    def _pick_states(
        self, state_logits, open_holds, sampling, temperature, top_k, generator, state_log=None
    ):
        """Per-key states for one POS row, with the hold-transition mask (ISSUE-RECORD ISS-09)."""
        if self.state_head == "joint":
            return self._pick_states_joint(
                state_logits, open_holds, sampling, temperature, top_k, generator, state_log
            )
        states = state_logits[0, -1].clone()
        if state_log is not None:
            states = states - state_log
        for column in range(COLUMNS):
            if column in open_holds:
                states[column, TAP] = float("-inf")
                states[column, HOLD_HEAD] = float("-inf")
            else:
                states[column, HOLD_BODY] = float("-inf")
                states[column, HOLD_TAIL] = float("-inf")
        if sampling:
            best = [self._sample(states[column], temperature, top_k, generator)
                    for column in range(COLUMNS)]
        else:
            best = [int(v) for v in states.argmax(dim=-1)]
        # A POS row must carry at least one non-none state (LITERATURE-REVIEW.md 7.3). NONE is
        # masked for every column before the argmax, so the fallback always lands on a legal state.
        if not any(best):
            row = states.clone()
            row[:, NONE] = float("-inf")
            key = int(row.max(dim=-1).values.argmax())
            best[key] = int(row[key].argmax())
        return best

    def _pick_states_joint(
        self, state_logits, open_holds, sampling, temperature, top_k, generator, state_log=None
    ):
        """One draw from the 5^4-way joint state softmax, masked to the legal hold transitions.

        This is the point of the joint head: the four column states are drawn together, so the
        sampled chord shape comes from the joint rather than the product of four marginals.
        """
        joint = state_logits[0, -1].clone()
        if state_log is not None:
            joint = joint - state_log
        legal = self._joint_legal(open_holds, joint.device)
        joint = joint.masked_fill(~legal, float("-inf"))
        if sampling:
            index = self._sample(joint, temperature, top_k, generator)
        else:
            index = int(joint.argmax())
        return joint_state_tuple(index)

    def _pick_next_marginal(
        self,
        struct_lp,
        pos_lp,
        state_logits,
        max_pos: int,
        used_positions=None,
        last_pos: int = -1,
        open_holds=(),
        temperature: float = 0.0,
        top_k: int = 0,
        generator=None,
        state_log=None,
        bar_gate_pos: int = 0,
    ):
        """Role-marginal head decode: choose BAR vs POS by marginalising the position out.

        The joint argmax emits BAR iff P(BAR) > P(POS_p) for every p, i.e. iff
        log p(s=POS) - log p(s=BAR) > -log max_p p(p). That penalty is at least log(max_pos) for a
        flat position head, so a spread position factor silently forces BAR and the decoder
        advances early. Marginalising instead gives
        P(POS) = sum_p P(POS_p) = p(s=POS) * sum_{legal p} p(p),
        which is p(s=POS) whenever every position is legal: the role decision becomes the
        structural head. Sampling the joint already equals sampling this, so the mode only changes
        greedy decoding.
        """
        sampling = bool(temperature and temperature > 0)
        legal = torch.arange(pos_lp.numel(), device=pos_lp.device) < max_pos
        if last_pos >= 0:
            legal[: last_pos + 1] = False
        if used_positions:
            for position in used_positions:
                if 0 <= position < legal.numel():
                    legal[position] = False
        if not bool(legal.any()):
            return HEAD_BAR, [0] * COLUMNS
        pos_scores = pos_lp.clone()
        pos_scores[~legal] = float("-inf")
        role_scores = torch.stack([
            struct_lp[0], struct_lp[1] + torch.logsumexp(pos_scores, dim=-1)
        ])
        role = (
            self._sample(role_scores, temperature, top_k, generator)
            if sampling
            else int(torch.argmax(role_scores))
        )
        if role == 0:
            if bar_gate_pos > 0:
                # Same early-BAR guard as _pick_next: only when the normal role draw chose BAR,
                # force the next row to continue the bar at its natural next position. Keeping
                # all legal positions (rather than only the tail) avoids a gap between the last
                # early row and the gate.
                chosen = (
                    self._sample(pos_scores, temperature, top_k, generator)
                    if sampling
                    else int(torch.argmax(pos_scores))
                )
                return HEAD_POS_BASE + chosen, self._pick_states(
                    state_logits, open_holds, sampling, temperature, top_k, generator,
                    state_log,
                )
            return HEAD_BAR, [0] * COLUMNS
        chosen = (
            self._sample(pos_scores, temperature, top_k, generator)
            if sampling
            else int(torch.argmax(pos_scores))
        )
        return HEAD_POS_BASE + chosen, self._pick_states(
            state_logits, open_holds, sampling, temperature, top_k, generator, state_log
        )

    @torch.no_grad()
    def generate(
        self,
        mel: torch.Tensor,
        difficulty: torch.Tensor,
        *,
        bars: int,
        max_steps: int | None = None,
        meter: int = 4,
        band: int | None = None,
        enc_band: int | None = None,
        bar_slots: list[int] | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        seed: int | None = None,
        use_cache: bool = True,
        struct_weight=None,
        pos_weight=None,
        state_weight=None,
        logit_adjust: bool = False,
        role_decode: str = "marginal",
        max_hold_beats: float | None = None,
        guard_report: list | None = None,
        plan: torch.Tensor | None = None,
        plan_gain: float = 1.0,
        plan_channel_gain=None,
        struct_bias: float = 0.0,
    ):
        """Decode exactly `bars` bars. Returns (head_ids, state_ids), starting with the first BAR.

        There is no EOS token: the length is the bar count. The model emits `bars` content bars and
        then the closing BAR, which is appended and stops the decode; positions already used in the
        current bar are masked. Evaluation passes the chart's bar count; generation passes the
        song's. use_cache
        runs the incremental KV-cache path, and max_steps defaults to the most rows the bar count
        and spans allow. temperature > 0 samples from softmax(logits / temperature) (optionally
        restricted to top_k); temperature 0 is greedy argmax.

        Greedy decoding is wrong for this task: the target is multimodal, so per-step argmax follows
        the marginal mode and collapses onto a deterministic coarse-grid template. Callers that draw
        a chart must pass temperature > 0; the default 0 (greedy) is kept only for reproducible
        reference decodes and tests. See docs/DEVELOPMENT-LOG.md.

        max_hold_beats enables the decode-time hold guard: a hold still open after that many beats
        is force-closed on the next row with a logged warning (see _apply_hold_guard). None keeps
        the historical behaviour. If guard_report is a list, one dict per correction is appended.
        """
        if bars < 1:
            raise ValueError("bars must be >= 1")
        if self.rope and (band is None or enc_band is None):
            raise ValueError(
                "RoPE models need banded masks: pass band and enc_band (the training values)"
            )
        if max_steps is None:
            # Every position at most once, plus one BAR per bar.
            max_steps = (sum(bar_slots) if bar_slots else bars * R * meter) + bars + 8
        # Without RoPE dec_pos only has max_tokens rows; with RoPE the row count is unbounded but
        # max_tokens is still the intended decode budget.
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
                weight = joint_class_weight(state_weight) if self.state_head == "joint" else state_weight
                state_log = torch.log(weight.clamp_min(1e-8))
        if role_decode not in ("marginal", "joint"):
            raise ValueError("role_decode must be 'marginal' or 'joint'")
        decode = self._generate_cached if use_cache else self._generate_uncached
        return decode(
            mel, difficulty, bars=bars, max_steps=max_steps, meter=meter, band=band,
            enc_band=enc_band, bar_slots=bar_slots, temperature=temperature, top_k=top_k,
            generator=generator, struct_log=struct_log, pos_log=pos_log, state_log=state_log,
            role_decode=role_decode, max_hold_beats=max_hold_beats, guard_report=guard_report,
            plan=plan, plan_gain=plan_gain, plan_channel_gain=plan_channel_gain,
            struct_bias=struct_bias,
        )

    @torch.no_grad()
    def _generate_uncached(
        self, mel, difficulty, *, bars, max_steps, meter, band, enc_band, bar_slots=None,
        temperature=0.0, top_k=0, generator=None, struct_log=None, pos_log=None, state_log=None,
        role_decode="marginal", max_hold_beats=None, guard_report=None, plan=None,
        plan_gain=1.0, plan_channel_gain=None, struct_bias=0.0,
    ):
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
                mel, head_in, state_in, difficulty, memory=memory, band=band, plan=plan,
                plan_gain=plan_gain, plan_channel_gain=plan_channel_gain,
            )
            struct_logits = self._bias_struct(struct_logits, struct_bias)
            if role_decode == "marginal":
                struct_lp, pos_lp = self.head_factors(
                    struct_logits, pos_logits, struct_log, pos_log
                )
                nxt, best = self._pick_next_marginal(
                    struct_lp[0, -1], pos_lp[0, -1], state_logits,
                    self._max_pos_for_bar(bar_spans, emitted, R * meter), used,
                    last_pos=last_pos, open_holds=open_holds,
                    temperature=temperature, top_k=top_k, generator=generator,
                    state_log=state_log,
                )
            else:
                head_logits = self.head_log_probs(
                    struct_logits, pos_logits, struct_log=struct_log, pos_log=pos_log
                )
                nxt, best = self._pick_next(
                    head_logits, state_logits,
                    self._max_pos_for_bar(bar_spans, emitted, R * meter), used,
                    last_pos=last_pos, open_holds=open_holds,
                    temperature=temperature, top_k=top_k, generator=generator,
                    state_log=state_log,
                )
            if nxt == HEAD_BAR:
                emitted += 1
                used = set()
                last_pos = -1
                heads.append(nxt)
                states.append(best)
                if emitted > bars:      # the closing BAR: all `bars` content bars are done
                    break
            else:
                last_pos = nxt - HEAD_POS_BASE
                used.add(last_pos)
                bar_index = max(emitted - 1, 0)
                slot = self._abs_slot(prefix, bar_spans, bar_index, last_pos, meter)
                best = self._apply_hold_guard(
                    best, open_holds, slot, bar_index, last_pos, max_hold_beats, guard_report
                )
                heads.append(nxt)
                states.append(best)
                for column, state in enumerate(best):
                    if state == HOLD_HEAD:
                        open_holds[column] = (slot, bar_index, last_pos)
                    elif state == HOLD_TAIL:
                        open_holds.pop(column, None)
        return heads, states

    @torch.no_grad()
    def _generate_cached(
        self, mel, difficulty, *, bars, max_steps, meter, band, enc_band, bar_slots=None,
        temperature=0.0, top_k=0, generator=None, struct_log=None, pos_log=None, state_log=None,
        role_decode="marginal", max_hold_beats=None, guard_report=None, plan=None,
        plan_gain=1.0, plan_channel_gain=None, struct_bias=0.0,
    ):
        self.eval()
        device = mel.device
        band = 10**9 if band is None else band
        memory = self.encode(mel, difficulty, enc_band, meter, bar_slots)
        if plan is None and self.plan_window_bars > 0:
            plan = self.predict_plan(memory, bar_slots)
        bar_spans = list(bar_slots) if bar_slots else None
        prefix = self._slot_prefix(bar_spans, bars, meter)
        cache = _DecoderKVCache(self.dec, memory)
        heads = [HEAD_BAR]
        states = [[0] * COLUMNS]
        emitted = 1
        used: set[int] = set()
        last_pos = -1
        open_holds: dict[int, tuple[int, int, int]] = {}
        for position in range(max_steps):
            previous_head = heads[-1]
            # The cached loop sees one row at a time, so it cannot count BARs; it carries the
            # musical coordinates forward instead (ISSUE-RECORD ISS-27).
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
            for index, layer in enumerate(self.dec.layers):
                x = cache.step(index, layer, x, position, is_bar, band)
            struct_logits, pos_logits = self._head_logits(x)
            state_logits = self._state_logits(x)
            struct_logits = self._bias_struct(struct_logits, struct_bias)
            if role_decode == "marginal":
                struct_lp, pos_lp = self.head_factors(
                    struct_logits, pos_logits, struct_log, pos_log
                )
                nxt, best = self._pick_next_marginal(
                    struct_lp[0, -1], pos_lp[0, -1], state_logits,
                    self._max_pos_for_bar(bar_spans, emitted, R * meter), used,
                    last_pos=last_pos, open_holds=open_holds,
                    temperature=temperature, top_k=top_k, generator=generator,
                    state_log=state_log,
                )
            else:
                head_logits = self.head_log_probs(
                    struct_logits, pos_logits, struct_log=struct_log, pos_log=pos_log
                )
                nxt, best = self._pick_next(
                    head_logits, state_logits,
                    self._max_pos_for_bar(bar_spans, emitted, R * meter), used,
                    last_pos=last_pos, open_holds=open_holds,
                    temperature=temperature, top_k=top_k, generator=generator,
                    state_log=state_log,
                )
            if nxt == HEAD_BAR:
                emitted += 1
                used = set()
                last_pos = -1
                heads.append(nxt)
                states.append(best)
                if emitted > bars:      # the closing BAR: all `bars` content bars are done
                    break
            else:
                last_pos = nxt - HEAD_POS_BASE
                used.add(last_pos)
                bar_index = max(emitted - 1, 0)
                slot = self._abs_slot(prefix, bar_spans, bar_index, last_pos, meter)
                best = self._apply_hold_guard(
                    best, open_holds, slot, bar_index, last_pos, max_hold_beats, guard_report
                )
                heads.append(nxt)
                states.append(best)
                for column, state in enumerate(best):
                    if state == HOLD_HEAD:
                        open_holds[column] = (slot, bar_index, last_pos)
                    elif state == HOLD_TAIL:
                        open_holds.pop(column, None)
        return heads, states

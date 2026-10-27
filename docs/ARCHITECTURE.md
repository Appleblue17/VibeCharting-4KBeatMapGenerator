# Architecture

Current model: v3 (`v3.pt`) plus an optional windowed plan head. The v1/v2 architectures and the
Stage 0 GOCT reproduction are archived; this document describes only what is in `src/vc4k/` today.

## 1. Task

Generate a 4K osu!mania chart from mono audio. Timing (BPM, offset, meter) is **input**, not
detected. Difficulty is a conditioning scalar (osu star rating). The output is a sequence of grid
rows rendered to a v14 `.osu`; inference is one whole-song pass.

## 2. Tokenizer

Authoritative summary in [TOKENIZER.md](TOKENIZER.md). In short:

- grid of `R = 48` positions per beat, 4 columns;
- one decoder step = one row: `BAR` or `POS(p)`;
- per-column state in `{none, tap, hold-head, hold-body, hold-tail}`;
- no EOS: the chart is decoded for a known number of bars, with one `BAR` per bar;
- a hold carries `hold-head` at its start row, `hold-body` at each later bar while it is open, and
  `hold-tail` at its end row.

## 3. Audio front-end

Beat-aligned log-Mel: 80 bins, one frame per 1/48-beat slot. A ConvNeXt-style stem
(`Conv -> GroupNorm -> GELU`, strides `1,2,2,2`, kernel 5) reduces the rate to ~4-6 tokens/beat;
the total stride is 8 and the receptive field is about 0.7 beat. The model normalises per sample
(`GroupNorm(1, C)`), so audio level does not shift the features.

## 4. Model

`V2Model` (subclass of `VC4KModel`, `src/vc4k/v2/model.py`), 13,688,692 parameters:

| part | detail |
| --- | --- |
| encoder | stem + 6 banded self-attention layers, band 64, RoPE, no summary tokens |
| decoder | 6 banded causal self-attention layers (band 16) + banded cross-attention, `cross_band=128` |
| positions | RoPE in self-attention; `bar_pos`, `dec_bar_pos`, `dec_inbar_pos` are absolute musical coordinates |
| output heads | factored `BAR/POS` + position softmax; joint (5^4=625)-way state head |
| conditioning | difficulty scalar added to encoder tokens and decoder queries |

The decoder self-attention mask is a causal band plus all preceding `BAR` rows, so a row can read
the chart global state without attending to every earlier row. Cross-attention reads the encoder
memory within `cross_band` audio tokens of the query absolute position; this is what gives the
model ~10 s of audio context per row (v2 had ~2.5 s).

### Plan head (optional)

When `plan_window_bars > 0`, `predict_plan` pools the encoder memory in 8-bar windows (optionally
concatenating the whole-song mean) and an MLP predicts three normalised channels:

1. `log1p(rows/bar) / 3`,
2. `log1p(events/row)` where events = tap + hold-head + hold-tail (`HOLD_BODY` excluded),
3. hold fraction = (hold-head + hold-tail) / events.

The head is trained with a window Huber and a chart-level absolute loss. The plan reaches the
decoder as a **per-window embedding**: `plan_proj` projects the three channels to `d_model` and the
result is added to every decoder input row in that 8-bar window. `plan_gain` scales the projection
without changing the weights; `plan_channel_gain` multiplies `(rows, cells, hold)` before the
projection, so rows can be amplified without raising the cells target. This replaced the old additive
logit bias, which was too weak/one-sided to control the row level (ISS-V4-02). The projection is
initialised non-zero and trained; old v4a checkpoints can seed `plan_out` through
`load_state(..., allow_plan_migration=True)`. The formal-run measurement is in
[EVALUATION.md](EVALUATION.md); issue: [ISS-V4-07](ISSUE-V4.md).

## 5. Training

- One whole song per sequence; `--crop` is a CPU smoke path only.
- Loss: structural CE (BAR/POS), position CE on POS rows, joint-state CE; optional class weights,
  auxiliary bar-density loss, hold-tail loss, plan Huber / chart-level / match losses.
- Difficulty reweight: sampling weights follow a rate/knee curve (`rate=0.3, knee=5.0` in v3) to
  lift the high-d share without dropping the hard tail.
- Optimiser: Adam, lr 2e-4, accum 8, AMP; cached mel; beatmapset-grouped train/val split.
- Warm start: `warm_start_state` copies name-and-shape matches and zero-initialises new layers as
  identity blocks; new heads are trained separately.

## 6. Inference

- Whole-song single pass with an incremental KV cache; the decoder stops after the known bar count
- Sampling at T=1.0 is the default (greedy collapses to a coarse-grid template).
- Hold guard: force-close a hold still open after `--max-hold-beats` (default 32; human p99.99 is
  about 40).
- `scripts/generate.py` writes `.osu` and optionally `.osz`; it reads architecture flags from the
  checkpoint config.

## 7. Evaluation

- Star rating via `rosu_pp`; rows/bar, cells/row, jack, hold, `ident_run`, one-hand runs,
  density standard deviation, window density correlation; onset F1 and micro-F1 for token quality.
- The fixed 30-song held-out set is excluded from training by `--exclude-sets`.

## 8. Layout

| Path | Role |
| --- | --- |
| `src/vc4k/` | corpus, timing, tokenizer, audio, dataset, model, train, evaluate, osu/osz writers |
| `src/vc4k/v2/model.py` | the current decoder (banded cross-attention, joint state) |
| `scripts/` | `train_stage1.py`, `generate.py`, `fetch_corpus.py`, diagnostics |
| `configs/` | `v3.toml`, `v4a4_planlevel_events.toml` |
| `archive/` | retired v1/v2 configs and scripts, kept for reference |

The old Stage 0 code (`goct/`) and the v1/v2 architecture paths are not part of the current model.


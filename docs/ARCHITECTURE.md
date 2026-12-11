# Architecture (v5)

Current production model: **v5 stage2** (`exports/models/v5_stage2.pt`, 18,629,754 parameters).
It is a style-conditioned, whole-song 4K osu!mania generator with a local window plan. The v1-v4
architectures and the plan-head research line are historical; see [VERSIONS.md](VERSIONS.md),
[v4/EVALUATION.md](v4/EVALUATION.md) and [v4/ISSUE-V4.md](v4/ISSUE-V4.md).

This document describes what is actually implemented in `src/vc4k/v5/`. The original v5 design
proposal, including ideas that were not adopted, is [v5/PLAN.md](v5/PLAN.md); results are
[v5/EXPERIMENTS.md](v5/EXPERIMENTS.md) and [v5/EVALUATION.md](v5/EVALUATION.md).

## 1. Task and interface

Input:

- mono audio;
- timing: constant BPM + offset (audio mode), or the source chart's timing (chart mode);
- difficulty: osu star rating;
- optional style: 7 normalized MSD residuals (Stream, Jumpstream, Handstream, Stamina,
  JackSpeed, Chordjack, Technical). MSD `Overall` is represented by the osu-star difficulty
  channel, not by the style vector.

Output: a 4-column chart on a musical grid, rendered to a v14 `.osu` and packaged as `.osz`.

Timing is **input, not detected**. Inference generates one whole song in one continuous pass;
there is no sliding window and no decoder pre-fill.

## 2. Data and tokenizer

- Corpus: the HuggingFace WebDataset `project-riz/osu-beatmaps`; the full fetched corpus is about
  16,400 usable 4K charts.
- v5 training used **1,854 charts** with a cached mel, of which **1,500** have MSD style labels;
  30 held-out beatmap sets are excluded by `--exclude-sets`.
- Grid: `R = 48` positions per beat, 4 columns. A 4/4 bar has 192 positions.
- One decoder step is one row: `BAR` or `POS(p)`. Each `POS` row carries one state per column
  from `{none, tap, hold-head, hold-body, hold-tail}`.
- `hold-body` is informational (re-asserts an open hold at bar boundaries); rendering pairs
  `hold-head` with `hold-tail`.
- No EOS: the chart is decoded for a known bar count and ends with a closing `BAR`.

Details: [TOKENIZER.md](TOKENIZER.md).

## 3. Audio front-end

- Beat-aligned log-Mel, 80 bins, one frame per 1/48-beat slot. The mel is cached per song and
  cropped to the generated bar range.
- ConvNeXt-style stem: `Conv -> GroupNorm -> GELU`, kernel 5, strides `1,2,2,2`; total stride 8,
  so the transformer sees roughly 4-6 audio tokens per beat.
- Per-sample `GroupNorm(1, C)` normalisation; audio level does not shift the features.

## 4. Backbone

`V5Model` subclasses the v2 backbone and adds the v5 conditioning path.

| part | detail |
| --- | --- |
| d_model | 256 |
| encoder | stem + 6 banded self-attention layers, band 64, RoPE |
| decoder | 6 banded causal self-attention layers (band 16) + banded cross-attention (`cross_band=128`) |
| positions | RoPE plus absolute musical coordinates (`bar_pos`, `dec_bar_pos`, `dec_inbar_pos`) |
| output heads | `BAR/POS` structural head + position softmax + joint `5^4 = 625` state head |
| difficulty | scalar embedding added to encoder tokens and decoder queries |

The decoder's causal mask is a local band plus all preceding `BAR` rows, so a row can read the
chart's global state without attending to every earlier row. Cross-attention reads a band of
audio memory around the row's absolute position.

## 5. v5 conditioning

### 5.1 Global style (7D)

The style vector is masked: any subset of the seven dimensions may be blank at inference and
during training.

- Each present dimension is projected by its own `Linear(1, d_model)`; a blank dimension uses a
  learned per-dimension `unknown` vector. The mask itself is also projected.
- The concatenated value/mask embeddings pass through an MLP to one `d_model` style embedding.
- The final projection is zero-initialised, so a freshly added conditioner starts as identity on
  the warm-started backbone.
- The style embedding is injected with **FiLM/AdaLN** at the decoder input and after every decoder
  layer: `h -> h * (1 + gamma) + beta`. Each adapter's last layer is zero-initialised.
- Training uses per-dimension dropout (0.25) and whole-vector dropout (0.1). At inference, a blank
  style is represented by the learned unknown embeddings.
- Classifier-free guidance applies to the **style channel only**; the window plan stays in both
  branches. The product path uses `cfg_scale=1.0`; the style experiments use 2.0.

### 5.2 Window plan (6 channels, 8 bars)

The chart-derived plan is computed per **non-overlapping 8-bar window**:

| channel | definition |
| --- | --- |
| rows/bar | `log1p(rows_per_bar) / log1p(32)` |
| cells/row | `log1p(cells_per_row) / log1p(4)` |
| hold fraction | `holds / cells` |
| jack rate | share of same-column gaps `<= 12` positions (a quarter beat) |
| min gap | minimum same-column gap in the window, in beats, clipped to 1 |
| abrupt max | max per-bar jack rate minus the window median |

Rows are POS rows (a chord is one row); cells are individual column events; holds count
heads and tails. Silent windows are kept as zero vectors.

The plan head mean-pools encoder memory over the same 8-bar spans and predicts the six channels.
A 2-layer `WindowPlanEncoder` with local attention (`radius=2` windows) turns the per-window
values into plan tokens. At each decoder step the token for the current window is added to the
style embedding and injected through the same FiLM path.

Training uses a Huber loss on the predicted plan. The decoder sees the teacher plan for a
scheduled fraction of steps and the detached predicted plan otherwise:

- stage 1: teacher probability 1.0;
- stage 2: linearly 1.0 -> 0.5 over 1,000 steps, plus 0.1 plan dropout.

This is a conditioning path, not a pooled auxiliary prediction head: the plan is fed to the
decoder at every step.

## 6. Training

v5 starts from `v4a21_census400_step450.pt` (the best plan-free checkpoint), reuses the backbone,
and zero-initialises the new style/plan modules.

| stage | steps | data | objective |
| --- | ---: | --- | --- |
| stage 1 | 10,000 | 1,854 charts; 1,500 with MSD style | chart CE + plan Huber + attention alignment (decays to 0) |
| stage 2 | 1,000 | same | chart CE + plan Huber; plan teacher 1.0 -> 0.5 |

- Loss: structural CE (`BAR/POS`), position CE, joint-state CE, `plan_weight=1.0` Huber, and an
  attention-alignment term.
- Alignment: stage 1 starts at 0.1 and decays over 2,000 steps; the 10k extension uses 0.01;
  stage 2 starts at 0.02 and decays over 500 steps. It is teacher-forced only.
- Optimiser: Adam, AMP, `accum=4`; stage 1 `lr=5e-5`, stage 2 `lr=2e-5`.
- One whole song per sequence; no windowing. Checkpoints persist the architecture config
  (stem strides, RoPE, attention, state head, window settings).
- A DAgger + contrastive-repetition stage 3 was tried and **rejected**: generated prefixes already
  contained pathological jacks, and fine-tuning collapsed hold fraction from 0.218 to 0.04-0.06.
  The production checkpoint is the stage-2 model, not stage 3. Diagnosis:
  [v5/EXPERIMENTS.md](v5/EXPERIMENTS.md) sections 11-13.

## 7. Inference

- Whole-song single pass with an incremental KV cache; the decoder emits the known number of bars.
- Sampling at `temperature=1.0`, `top_k=0`; greedy decoding collapses to a coarse template.
- Hold guard: force-close a hold still open after `max_hold_beats=32`.
- Early-BAR gate (on by default at 0.5): once a non-empty bar reaches `bar_gate` of its span,
  `BAR` may close it; before that the decoder is masked to continue the bar's own rhythm.
  Empty bars stay empty, and `--bar-gate 0` disables the guard.
- Same-column min-gap repair (on by default): `threshold_ms = clamp(105 - 9*star, 30, 100)`.
  Taps that violate the gap are moved to a free column at the same beat, otherwise removed; holds
  are never moved and are removed if they violate.
- Output packaging transcodes non-MP3 audio (e.g. Ogg Opus mislabeled as `audio.mp3`) to real MP3.

The product pipeline in `src/vc4k/inference.py` handles both input modes, progress callbacks,
repair, metadata replacement, `.osu` writing and `.osz` packaging. CLI and web panel share it.

## 8. Evaluation

Primary protocol: 15 held-out sets, seed 0, difficulty set to the human chart's osu star,
unconditional style, predicted plan. A second independent 15-set held-out split checks
generalisation. Style control is evaluated separately on 6 held-out songs x 2 seeds x cfg 2.0,
rescoring generated charts with Etterna 0.72.3.

Metrics:

- osu star signed/absolute error, slope, correlation, `|err|>1/2`;
- Etterna MSD Overall and the seven style dimensions;
- rows/bar, cells/row, hold fraction, jack rate, density sd, one-hand runs;
- `ident_run` (longest run of identical column sets), `rep25`/`rep50` (share of close row
  pairs sharing a column), top-k n-gram repetition warnings;
- subdivision-stratified micro-F1 for token quality.

Full numbers: [v5/EVALUATION.md](v5/EVALUATION.md).

## 9. Layout

| path | role |
| --- | --- |
| `src/vc4k/v5/` | V5Model, style/plan conditioning, window features, loss, self-prefix |
| `src/vc4k/v2/` | shared banded encoder/decoder backbone |
| `src/vc4k/tokenizer.py`, `timing.py`, `audio.py` | grid, timing schedule, mel front-end |
| `src/vc4k/inference.py` | product pipeline (audio/chart input -> repair -> `.osz`) |
| `src/vc4k/cli.py`, `web.py` | CLI and FastAPI panel |
| `scripts/v5/` | training, generation, plan/style probes |
| `scripts/hpc/` | audit, prefix generation, cluster jobs |
| `docs/v5/` | v5 design, experiment log, evaluation summary |

## 10. Historical notes

- **v3** was the first stable whole-song model (13.7M parameters, no style/plan). It is archived.
- **v4a** added an 8-bar plan head. The hidden projection was dead, the logit bias was too weak,
  and the coupled plan line never passed its gates. Its useful outcome was the plan-free
  `v4a21` checkpoint used to initialise v5.
- **v6/v7** tested 8k-chart training and an 8D style (7 MSD + hold ratio). v7 looked competitive on
  a 3-song probe but degraded on the full 15-song evaluation; it is archived, not production.

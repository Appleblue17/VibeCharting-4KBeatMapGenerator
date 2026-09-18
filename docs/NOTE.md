# Development Notes

> Short-term temp document: records only the current progress, TODOs, and cautions; it keeps no
> history. For historical changes, see `docs/CHANGELOG.md`.

## Current

- **Design settled.** Token / position representation (`LITERATURE-REVIEW.md` §7): bar-relative grid
  at **`R = 48` positions per beat**, `{BAR, POS, EOS}` discrete head + 4 per-key state heads over
  `{none, tap, hold-head, hold-body, hold-tail}`; one `BAR` per bar (no index), whose hidden state is
  the global memory anchor; `TS` as input conditioning; `hold-body` at each bar boundary.
- **Long context settled.** **No sliding window and no pre-fill** (`ARCHITECTURE.md` §6): whole-song
  encode, one continuous causal decoder over the whole chart, bounded **attention span** (local band
  + per-bar summaries), rolling KV buffer at inference.
- **Stage 0 complete.** GOCT reproduced on CPU (`.venv-goct`: Python 3.14 + torch 2.9.1+cpu), mean
  onset-F1 `~0.87` over 5 songs against the paper's 84.6 %, plus a token→`.osu` renderer and
  timing-only (notes-less) chart support. See `DEVELOPMENT-LOG.md` / `GOCT-INFERENCE.md`.
- **Stage 1 started: tokenizer done** (`src/vc4k/tokenizer.py`, 45 tests pass). 12/13 local charts
  round-trip exactly (grid-cell exact); Longinus has 757 duplicate notes + 8 same-cell conflicts,
  flagged by `count_collisions` for the corpus filter.
- **Primary corpus chosen:** `project-riz/osu-beatmaps` on HF (streamable WebDataset; full `.osu`
  content + difficulty and popularity labels). Sample fetch helper: `goct/fetch_samples.py`.
- **Layout.** Stage 0 lives entirely in the root-level `goct/` folder (code, scripts, env, tests);
  our code is `src/vc4k/` and `scripts/`, with the shared `src/vc4k/osu_writer.py`. Our environment
  is `.venv` (`scripts/setup_env.sh`), separate from GOCT's `.venv-goct` (`goct/setup_env.sh`).
  `README.md` is the concise setup / training / inference guide.
- **Stage 1 real-corpus pass (first).** 205 usable 4K charts fetched live via the HF mirror; 3000 CPU
  steps on 8421 train / 2257 validation two-bar examples give **val loss 13.99 → 1.78** and
  greedy-decode **mean micro-F1 0.2268** — the first non-zero chart F1 from real data, but far from
  the Stage 0 GOCT baseline (~0.87 on its own onset counter, a looser metric). See
  `DEVELOPMENT-LOG.md`.
- **Whole-song + KV cache landed.** Whole-song is now the **default** (`--crop` opts into bar
  windows) via `dataset.whole_song_example`; meter-aware pooling via `Example.bar_slots`; positional
  caps raised to 16384 (old checkpoints still load). Inference has an incremental KV cache and a
  single-pass path. Evaluation aggregates per-subdivision micro-F1
  (`merge_reports`). Stage 2 tempo/meter/triplet round-trips pass. `docs/SERVER-READINESS.md`
  records what remains before the server run.
- **First CPU validation pass done.** 150-chart subset, `d_model=160` 3+3, `conv_stride=8`, 400 steps:
  train 13.92 -> 1.26, val 14.03 -> 1.84, greedy micro-F1 **0.1750**; a rendered 33-bar chart parsed
  as valid 4K mania. The trainer gained logging/checkpoint/resume and a length guard; `generate`
  gained `max_bars` and now restores `conv_stride`. The training server is not in `~/.ssh` yet.
- **ConvNeXt-style stem.** `--stem-strides` (default `1,2,2,2`; also try `4,2,2`) builds
  `Conv -> GroupNorm -> GELU` blocks; the legacy two-conv stem is kept for old checkpoints when the
  flag is empty. The banded-attention implementation estimate is in `docs/SERVER-READINESS.md` §J.

## Done (Stage 1)

- 1. Tokenizer · 2. Audio front-end (GOCT-exact) · 3. Dataset cropping · 4. Model: banded attention
  with **per-bar summaries on both sides** (encoder pooled bar tokens; decoder `BAR` anchors) ·
  5. Overfit-one-song gate · 6. Subdivision micro-F1. Pipeline test passes at micro-F1 1.0 (71 tests).

## Next (Stage 1)

- **Corpus reader**: done and now **live-tested** (`src/vc4k/corpus.py`). `huggingface.co` is still
  reset from this machine, but the standard mirror works: `HF_ENDPOINT=https://hf-mirror.com`
  (205 usable 4K charts fetched into `data/vc4k/samples/`).
- **Real training**: first CPU pass done on 205 fetched charts (`data/vc4k/out/stage1_real.pt`); a
  **server run at larger scale** is still needed to reach a usable model.
- **KV cache**: done (`generate(use_cache=True)`, verified equal to the uncached path).
- **Evaluation**: per-subdivision aggregation done; a difficulty regressor is still missing.
- **Data analysis**: subdivision frequency (esp. 32nd and finer) to set loss weights; reproducible via
  `scripts/analyze_corpus_stats.py`.

## Cautions

- Do not run git operations without confirmation (`AGENT-WORKFLOW.md`).
- Docs-first: update the relevant docs before changing code.
- Do not install system packages/environments automatically; propose a Dockerfile or a designated
  setup script instead.
- `load_mono` falls back to the system `ffmpeg` for files libsndfile cannot fully read (some long
  Ogg Opus); `ffmpeg` is already present on this machine but is an optional dependency.
- Charts with pathological timing (several uninherited points inside one beat) produce sub-beat
  bars; `timing.has_sane_timing` rejects them in the corpus filter and `examples_for_chart` skips
  any sub-beat crop. 16/205 of the first fetch are affected.
- Some architecture items are still open — do not treat `ARCHITECTURE.md` §11 as settled.
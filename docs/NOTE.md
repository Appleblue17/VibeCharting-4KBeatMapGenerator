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
  content + difficulty and popularity labels). Sample fetch helper: `scripts/fetch_goct_samples.py`.

## Done (Stage 1)

- 1. Tokenizer · 2. Audio front-end (GOCT-exact) · 3. Dataset cropping · 4. Model: banded attention
  with **per-bar summaries on both sides** (encoder pooled bar tokens; decoder `BAR` anchors) ·
  5. Overfit-one-song gate · 6. Subdivision micro-F1. Pipeline test passes at micro-F1 1.0 (71 tests).

## Next (Stage 1)

- **Corpus reader**: done (`src/vc4k/corpus.py`, offline-tested); live HF access blocked here.
- **Real training**: multi-song training + checkpointing (server).
- **KV cache**: `generate` currently recomputes the prefix each step.
- **Data analysis**: subdivision frequency (esp. 32nd and finer) to set loss weights; reproducible via
  `scripts/analyze_corpus_stats.py`.

## Cautions

- Do not run git operations without confirmation (`AGENT-WORKFLOW.md`).
- Docs-first: update the relevant docs before changing code.
- Do not install system packages/environments automatically; propose a Dockerfile or a designated
  setup script instead.
- Some architecture items are still open — do not treat `ARCHITECTURE.md` §11 as settled.
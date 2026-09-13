# Development Notes

> Short-term temp document: records only the current progress, TODOs, and cautions; it keeps no
> history. For historical changes, see `docs/CHANGELOG.md`.

## Current

- Design round complete: the token / position representation is settled (`LITERATURE-REVIEW.md` §7),
  `ARCHITECTURE.md` is drafted, and `DEVELOPMENT-LOG.md` has been started.
- Engine of record: start from **GOCT** (`external/goct_ismir2023`) with three departures — our audio
  front-end, an 8-bar sliding-window context, and the bar-relative tokenizer.

## Next

- **Stage 0:** reproduce GOCT. Code and splits are cloned; raw `.osu` files and audio still need to
  be obtained.
- **Stage 1 data analysis:** subdivision frequency (especially 32nd and finer) in the raw corpus.
  Validates the position-grid resolution (recommended `R = 48` positions per beat, matching GOCT) and
  sets subdivision loss weights.
- Context strategy is **decided**: an 8-bar sliding window with a flat encoder (ITGPT-style
  hierarchy deferred; see `ARCHITECTURE.md` §6). Remaining: ablate 8 vs 16 bars.

## Cautions

- Do not run git operations without confirmation (`AGENT-WORKFLOW.md`).
- Docs-first: update the relevant docs before changing code.
- Some architecture items are still open — do not treat `ARCHITECTURE.md` §11 as settled.

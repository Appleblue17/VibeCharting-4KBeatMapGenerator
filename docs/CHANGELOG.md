# Changelog

> Records important changes to the project. Format based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- `docs/LITERATURE-NOTES.md`: quick reading notes on the 4K chart-generation literature (chart generation / symbolic music / audio front-end / backbones).
- `docs/LITERATURE-REVIEW.md`: literature review draft mapping existing work to this project's design decisions and listing the gaps. Includes §5b (GOCT vs ITGPT context design), §5c (benchmarking and metric definitions), and §6b (our positioning and staged plan).
- `refs/`: 24 paper PDFs covering charting, symbolic music, audio front-end, and backbones.
- `external/`: cloned repositories — `goct_ismir2023` (closest prior work), `AutoOsu`, `remi`, `compound-word-transformer`, `osu-diffusion`, `MusicTransformer-pytorch`.
- `docs/ARCHITECTURE.md`: initial technical design draft — goal/scope, task definition, data and timing inputs, representation, audio front-end, model, training, inference, evaluation, and the staged plan.
- `docs/LITERATURE-REVIEW.md` §7: token & position representation decision — bar-relative 12-positions-per-quarter grid, `{BAR, POS, EOS}` discrete head + 4 per-key state heads, `hold-body` rules, sparse-vs-dense-vs-one-shot analysis, and a prior-art comparison.
- `docs/DEVELOPMENT-LOG.md`: running record of key decisions and problems.

### Changed

- Translated the project documentation (`ARCHITECTURE.md`, `AGENT-WORKFLOW.md`, `NOTE.md`, `CHANGELOG.md`) from Chinese to English.
- `AGENT-WORKFLOW.md`: commit messages are now written in English, consistent with the project's English documentation.
- Settled the tokenizer / position design (see `LITERATURE-REVIEW.md` §7): time signature and BPM are taken as input rather than inferred; a bar-relative metric grid is adopted.
- Decided the long-context strategy: a **sliding window of 8 bars**, sized in bars rather than seconds, with a flat encoder. The ITGPT-style hierarchical encoder is deferred. This supersedes the earlier informal "~20–30 s" target.

### Fixed

# Development Notes

> Short-term temp document: records only the current progress, TODOs, and cautions; it keeps no
> history. For historical changes, see `docs/CHANGELOG.md`.

## Current

- **Design settled.** Token / position representation (`LITERATURE-REVIEW.md` §7): bar-relative grid
  at **`R = 48` positions per beat**, `{BAR, POS, EOS}` discrete head + 4 per-key state heads over
  `{none, tap, hold-head, hold-body, hold-tail}`; `TS` as input conditioning; `hold-body` at each
  bar boundary. Context: an **8-bar sliding window** with a flat encoder (`ARCHITECTURE.md` §6).
- **Code started.** `src/vc4k/osu.py` (parser) and `src/vc4k/timing.py` (beat/bar conversion);
  6 tests passing. **No torch and no GPU on this machine** — local work is development only.
- **Stage 0 reproduced.** GOCT's released osu!mania model runs end-to-end on CPU
  (`.venv-goct`: Python 3.14 + torch 2.9.1+cpu). Mean onset-F1 `~0.87` over 5 songs, against the
  paper's 84.6%. See `DEVELOPMENT-LOG.md`.
- **Primary corpus chosen:** `project-riz/osu-beatmaps` on HF (streamable WebDataset; full `.osu`
  content + difficulty and popularity labels). Sample fetch helper: `scripts/fetch_goct_samples.py`.

## Next

- **Tokenizer** (`R = 48`): encode `.osu` → rows → tokens, decode back, with round-trip tests.
- **HF streaming reader**: tar-over-HTTP-range, filtered to osu!mania 4K.
- **Stage 0**: a single-song GOCT inference harness (needs a torch environment, the checkpoint, and a
  CPU/GPU device patch).
- **Stage 1 data analysis**: subdivision frequency (esp. 32nd and finer) to set loss weights.

## Cautions

- Do not run git operations without confirmation (`AGENT-WORKFLOW.md`).
- Docs-first: update the relevant docs before changing code.
- Do not install system packages/environments automatically; propose a Dockerfile or a designated
  setup script instead.
- Some architecture items are still open — do not treat `ARCHITECTURE.md` §11 as settled.

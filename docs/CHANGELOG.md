# Changelog

> Records important changes to the project. Format based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- Whole-song training and single-pass inference with a KV cache, stratified (per-subdivision) micro-F1 aggregation, and Stage 2 tempo/meter/triplet validation. See the entries below.
- `README.md`: concise setup / training / inference guide for the project.
- `src/vc4k/osu_writer.py`: generic note-to-`.osu` helpers (`Note`, `notes_to_hitobject_lines`, `replace_hitobjects`, `strip_online_ids`), split out of `render.py` so the shared writer no longer lives with GOCT code.
- `scripts/train_stage1.py`: `--conv-stride`, positional-table flags, `--max-enc-tokens` length guard, `--limit`, per-step JSONL logging (`--log-every`), periodic checkpoints (`--save-every`), validation cadence (`--val-every`, `--val-loss-examples`) and `--resume`.
- `VC4KModel.generate(..., max_bars=...)`: stop after a song's bar count instead of running past it when EOS is not predicted.
- `ConvStem`: configurable ConvNeXt-style stack of `Conv -> GroupNorm -> GELU` blocks via `--stem-strides` (e.g. `1,2,2,2`, `4,2,2`); the legacy two-conv stem is retained for old checkpoints.
- `src/vc4k/attention.py`: genuinely sparse banded self-attention. It scores only the keys the mask allows (encoder: local window + per-bar summaries; decoder: causal window + preceding BARs), so training is `O(T*(band+bars))` instead of the dense `O(T^2)`. `BandedSelfAttention` keeps `nn.MultiheadAttention` parameter names; `BandedEncoderLayer`/`BandedDecoderLayer` and their stacks keep the `enc.layers.N`/`dec.layers.N` state-dict keys; `--attention dense` keeps the old masks as a reference.
- `scripts/train_stage1.py`: `--attention {banded,dense}` and `--dropout` flags; the bar-position table is now `--max-bars` (default 1024) and is inferred from the checkpoint on `--eval-only` / `generate`.

### Changed

- Encoder/decoder self-attention now runs through the custom banded layers by default; existing checkpoints load unchanged because the parameter names and state-dict keys are preserved.
- Organized the Stage 0 reproduction: GOCT code, scripts, tests and its own environment now live in a root-level `goct/` folder, fully separate from `src/vc4k` and `scripts/`; `src/vc4k/render.py` was split into `src/vc4k/osu_writer.py` (ours) and `goct/render.py` (GOCT token decoding).
- Added the project's own environment: `scripts/setup_env.sh` builds `.venv` (numpy/scipy/soundfile/librosa/pytest + CPU torch). GOCT keeps its separate `.venv-goct` via `goct/setup_env.sh`.
- Whole-song processing is now the default in `train_stage1.py` and `generate.py`; `--crop` opts into fixed-size bar windows.
- `scripts/generate.py` restores `conv_stride` from the checkpoint (it previously assumed 4, misaligning bar summaries for stride-8 checkpoints).

- `docs/LITERATURE-NOTES.md`: quick reading notes on the 4K chart-generation literature (chart generation / symbolic music / audio front-end / backbones).
- `docs/LITERATURE-REVIEW.md`: literature review draft mapping existing work to this project's design decisions and listing the gaps. Includes §5b (GOCT vs ITGPT context design), §5c (benchmarking and metric definitions), and §6b (our positioning and staged plan).
- `refs/`: 24 paper PDFs covering charting, symbolic music, audio front-end, and backbones.
- `external/`: cloned repositories — `goct_ismir2023` (closest prior work), `AutoOsu`, `remi`, `compound-word-transformer`, `osu-diffusion`, `MusicTransformer-pytorch`.
- `docs/ARCHITECTURE.md`: initial technical design draft — goal/scope, task definition, data and timing inputs, representation, audio front-end, model, training, inference, evaluation, and the staged plan.
- `docs/LITERATURE-REVIEW.md` §7: token & position representation decision — bar-relative grid at `R = 48` positions per beat, `{BAR, POS, EOS}` discrete head + 4 per-key state heads, `hold-body` rules, sparse-vs-dense-vs-one-shot analysis, and a prior-art comparison.
- `docs/DEVELOPMENT-LOG.md`: running record of key decisions and problems.
- Stage 0 reproduction harness (GOCT on CPU), now under the root-level `goct/`: `bridge.py` (package-name and device bridge), `data.py` (per-song preprocessing), `infer.py` (greedy generation + onset F1), `render.py` (GOCT token-to-`.osu` renderer).
- `goct/`: `setup_env.sh` (isolated `.venv-goct`), `fetch_samples.py` (HF WebDataset sample fetcher), `patch_cpu.py` (device patch), and its own `tests/`.
- `docs/GOCT-INFERENCE.md`: how to run GOCT inference for one song (inputs, command, outputs).
- `src/vc4k/render.py` (later `goct/render.py`): decodes GOCT chart tokens and renders a v14 osu!mania `.osu`, with unit and round-trip tests (`goct/tests/test_render.py`).
- `goct/data.py`: supports charts with an empty `[HitObjects]` (timing-only path) and a difficulty override.
- `src/vc4k/osz.py`: packages a rendered chart and its audio into an importable `.osz`; strips `BeatmapID`/`BeatmapSetID` and transcodes non-MP3 audio (the HF compressed variant is Ogg Opus named `.mp3`, which osu! stable cannot play) (`tests/test_osz.py`).
- `docs/GOCT-INFERENCE.md` §6: how to import generated charts into osu! on Linux.
- Support for osu!(lazer) `osu file format v128`: BOM-tolerant parsing, a transparent v14 copy for GOCT's parser, and a `--format-version` option on the renderer (`14` stable / `128` lazer).
- `scripts/analyze_corpus_stats.py`: reproducible per-chart stats (rows, bars, audio frames, encoder token counts after a 4×/8× stem) and the 1/48-grid residual check, so the numbers cited in `DEVELOPMENT-LOG.md` can be regenerated.
- `src/vc4k/audio.py`: beat-aligned log-Mel front-end (one frame per 1/48-beat slot), verified to reproduce GOCT's mel exactly modulo GOCT's filter-sr and beat-origin quirks (`tests/test_audio.py`).
- `scripts/train_stage1.py` + multi-example helpers in `src/vc4k/train.py`: first multi-song training pass with mel caching; `log_mel` vectorized (~0.7 s/song).
- `src/vc4k/dataset.py` (whole-chart bar cropping), `src/vc4k/model.py` (multi-rate conv stem + transformer encoder/causal decoder with a BAR/POS/EOS head and four per-key state heads) and `src/vc4k/train.py` (per-head cross-entropy plus an overfit-one-song smoke gate).
- `src/vc4k/model.py`: banded local attention plus one pooled summary token per bar in the encoder, and a decoder mask combining a local band with **all preceding `BAR` tokens**. `src/vc4k/evaluate.py`: subdivision-stratified micro-F1 over `(bar, pos, column, kind)` events; `tests/test_pipeline.py` runs audio → mel → model → decode → F1.
- `src/vc4k/corpus.py` and `scripts/fetch_corpus.py`: streaming HF `project-riz/osu-beatmaps` reader (WebDataset tar over HTTP, mania-4K + no-collision filter, `data/vc4k/samples/` cache) with offline tar/PAX tests.
- `src/vc4k/corpus.py`: honours the standard `HF_ENDPOINT` environment variable (default `https://huggingface.co`), so a reachable mirror (`https://hf-mirror.com`) can stream the WebDataset when HF is blocked; the live path is now exercised (205 charts fetched).
- `src/vc4k/audio.py`: `load_mono` falls back to a system `ffmpeg` decode when libsndfile reports a valid long Ogg Opus as malformed; `train_stage1.py` skips a chart whose audio still fails.
- `src/vc4k/timing.py`: `has_sane_timing` rejects charts whose timing implies sub-beat bars; used by the corpus filter, the crop loop, and the training script.
- `scripts/train_stage1.py`: beatmapset-grouped train/validation split (no audio leakage), mel-per-chart caching, `--eval-examples` / `--eval-only` for greedy-decode F1, with whole-song the default and `--crop` for fixed-size windows. `--eval-only` now rebuilds the model from the checkpoint's own config and positional-table shapes.
- `src/vc4k/model.py`: incremental KV-cache decoding (`_DecoderKVCache`, `generate(use_cache=...)`) that keeps the banded mask's exact key set; positional tables default to 16384; meter-aware bar-summary pooling via `encode(bar_slots=...)`.
- `src/vc4k/dataset.py`: `whole_song_example` and `Example.bar_slots` for whole-chart sequences and meter changes.
- `src/vc4k/evaluate.py`: `counts` / `merge_reports` for corpus-level, per-subdivision micro-F1.
- `scripts/generate.py`: whole-song single-pass generation by default (`--crop` for windows); positional caps inferred from the checkpoint.
- `docs/SERVER-READINESS.md`: pre-server checklist.
- `tests/test_stage2.py`: tempo / meter / triplet validation.
- `src/vc4k/tokenizer.py`: our `R = 48` chart tokenizer — `.osu` + timing → token rows (`BAR`/`POS`/`EOS` + 4 per-key states) and back, with `count_collisions` for representability filtering and a token→`.osu` renderer (`tests/test_tokenizer.py`). `TimingSchedule` gained `bar_start_beat` / `meter_of_bar`.

### Changed

- Translated the project documentation (`ARCHITECTURE.md`, `AGENT-WORKFLOW.md`, `NOTE.md`, `CHANGELOG.md`) from Chinese to English.
- `AGENT-WORKFLOW.md`: commit messages are now written in English, consistent with the project's English documentation.
- Settled the tokenizer / position design (see `LITERATURE-REVIEW.md` §7): time signature and BPM are taken as input rather than inferred; a bar-relative metric grid is adopted.
- Decided the long-context strategy: a **sliding window of 8 bars**, sized in bars rather than seconds, with a flat encoder. The ITGPT-style hierarchical encoder is deferred. This supersedes the earlier informal "~20–30 s" target.
- Revised the long-context design (supersedes the entry above): dropped the 8-bar sliding window and decoder pre-fill in favour of a **whole-song** encode plus a single continuous causal decoder whose **attention span** (not sequence length) is bounded by a local band and per-bar summary tokens. See `ARCHITECTURE.md` §4–§6, §8, §11.
- Tokenizer schema: one `BAR` token per bar, carrying no index; its hidden state is the per-bar global memory anchor (`LITERATURE-REVIEW.md` §7.3).

### Fixed

- The encoder's `bar_pos` table was fixed at 256 bars, so songs longer than 256 bars crashed in `encode` even when the attention mask would have fit; it is now `max_bars` (default 1024; corpus max 473).
- `dataset.crop_mel` returned a short or empty crop for bars past the end of the audio, crashing the conv stem (`padded input size 4, kernel size 5`); crops are now padded/truncated to the exact `slot1 - slot0` length.
- `examples_for_chart` skipped nothing for degenerate timing, producing sub-beat crops; it now skips any crop spanning less than one beat.
- `--difficulty` was silently ignored whenever a cached `.osu.json` existed, because it was only applied while building the cache. It is now applied on every run and kept out of the cache.
- Rendered charts could import as silent: the HuggingFace `compressed` audio is Ogg Opus named `.mp3`, which osu! stable cannot decode; packaging now transcodes to a real MP3.
- Repaired literal `~~` sequences that had been written into `docs/DEVELOPMENT-LOG.md` and the `osu.py` / `goct/data.py` docstrings where backticks were intended.

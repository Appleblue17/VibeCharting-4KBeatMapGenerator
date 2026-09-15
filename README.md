# VibeCharting 4K

Generate osu!mania **4K** beatmaps from audio. The goal is to match or beat existing automatic
charting (Mapperatorinator) on playability and quality using whatever methods work best. The
technical design is in `docs/ARCHITECTURE.md`.

## Status

- **Stage 0 - GOCT baseline reproduced** (mean onset-F1 ~0.87 on CPU). Code lives in
  `src/vc4k/goct/`.
- **Stage 1 - our pipeline works end to end**: tokenizer, beat-aligned log-Mel, banded-attention
  model with per-bar summaries, whole-song training and single-pass inference with a KV cache,
  stratified evaluation, and a streaming corpus reader. A first CPU pass reaches val loss 1.78 /
  micro-F1 0.23; a server run is needed for a usable model.
- **Stages 2-5** (musical position, difficulty fidelity, style control, polyrhythm/playability) are
  not started.

## Layout

| Path | What |
|---|---|
| `src/vc4k/` | our code: parser, timing, tokenizer, audio, dataset, model, train, evaluate, corpus |
| `src/vc4k/osu_writer.py` | shared note -> `.osu` writer |
| `src/vc4k/goct/` | **Stage 0 only**: GOCT pretrained-model reproduction |
| `scripts/` | our entry points (`fetch_corpus.py`, `train_stage1.py`, `generate.py`) |
| `scripts/goct/` | **Stage 0 only**: `setup_env.sh`, `fetch_samples.py`, `patch_cpu.py` |
| `docs/` | design, literature review, logs, GOCT guide |

## Setup

The project runs on CPU with Python and PyTorch. The environment (shared with the Stage 0 baseline
for now) is created by `scripts/goct/setup_env.sh`:

    bash scripts/goct/setup_env.sh
    source .venv-goct/bin/activate

Run everything from the repository root. Check the setup:

    .venv-goct/bin/python -m pytest -q        # 82 tests

## Data

The corpus is the HuggingFace WebDataset `project-riz/osu-beatmaps`. `huggingface.co` is blocked
from some networks; point `HF_ENDPOINT` at a mirror:

    HF_ENDPOINT=https://hf-mirror.com .venv-goct/bin/python scripts/fetch_corpus.py --count 200

This streams the tar over HTTP and stops once `--count` usable mania-4K charts are saved under
`data/vc4k/samples/` (audio + `.osu` + `meta.json`).

## Train

    .venv-goct/bin/python scripts/train_stage1.py \
        --data data/vc4k/samples --steps 3000 --d-model 96 --band 16 --enc-band 64 \
        --out data/vc4k/out/stage1_real.pt

Mel is cached under `data/vc4k/mel/`; checkpoints and the log go to `data/vc4k/out/`. Validation
holds out whole beatmapsets, so no song appears in both splits.

Add `--whole-song` to train on one whole-chart sequence per song (the design's regime; slower on
CPU). Without it, training uses 2-bar crops.

Evaluate a saved checkpoint without retraining:

    .venv-goct/bin/python scripts/train_stage1.py --data data/vc4k/samples \
        --out data/vc4k/out/stage1_real.pt --eval-only --eval-examples 20

## Inference

Generate a chart for one song from a trained checkpoint:

    PYTHONPATH=src .venv-goct/bin/python scripts/generate.py \
        --osu data/vc4k/samples/<setid>_<bid>/<bid>.osu \
        --out data/vc4k/out/chart.osu --osz-dir data/vc4k/out

By default it decodes non-overlapping 2-bar windows. Add `--whole-song` for a single
autoregressive pass over the whole chart (uses the incremental KV cache; slow on CPU).
`--difficulty X` overrides the conditioning value; `--max-windows N` is a quick smoke test. The
`.osz` can be imported into osu! (stable or lazer).

The Stage 0 GOCT reference model has its own guide: `docs/GOCT-INFERENCE.md`
(`python -m vc4k.goct.infer --osu ...`).

## Notes

- Generated charts are not usable yet: Stage 1 is a working pipeline, not a finished model.
- Read `docs/ARCHITECTURE.md` (design), `docs/LITERATURE-REVIEW.md` (prior art and token spec),
  `docs/DEVELOPMENT-LOG.md` (decisions and problems), and `docs/NOTE.md` (current state).

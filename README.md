# VibeCharting 4K

Generate osu!mania **4K** beatmaps from audio. The goal is to match or beat existing automatic
charting (Mapperatorinator) on playability and quality using whatever methods work best. The
technical design is in `docs/ARCHITECTURE.md`.

## Status

- **Stage 0 - GOCT baseline reproduced** (mean onset-F1 ~0.87 on CPU). Code lives in `goct/`.
- **Stage 1 - first usable model**: `formal4_15000.pt` generates full-length,
  difficulty-conditioned 4K charts with **sparse banded self-attention**, **whole-song training by
  default**, single-pass KV-cache inference and a **decode-time hold guard**. On the 30-chart
  held-out benchmark it reaches corr(rows/bar, bar energy) +0.485 vs the human reference +0.540.
  Our best checkpoint (`dbg_ctrl.pt`, a short fine-tune of 15k) reaches +0.550 and **beats
  Mapperatorinator V32 (+0.487) by +0.063 (t=2.32, 22/30 songs)**; plain 15k ties it. See
  `docs/COMPARISON.md`, `docs/MODEL-CARD.md` and `docs/ABLATIONS.md`. Human playability is not yet
  measured.
- **Stage 2** (tempo / meter / triplet) is validated; **Stages 3-5** (difficulty fidelity, style
  control, polyrhythm / playability) are not started. See `docs/SERVER-READINESS.md`.

## Layout

| Path | What |
|---|---|
| `src/vc4k/` | our code: parser, timing, tokenizer, audio, dataset, model, train, evaluate, corpus |
| `src/vc4k/osu_writer.py` | shared note -> `.osu` writer |
| `scripts/` | our entry points (`setup_env.sh`, `fetch_corpus.py`, `train_stage1.py`, `generate.py`) |
| `goct/` | **Stage 0 only**: GOCT reproduction (its own code, scripts and env) |
| `docs/` | design, literature review, logs, GOCT guide |

## Setup

The project runs on CPU with Python and PyTorch. Build our own environment (separate from the
Stage 0 GOCT environment):

    bash scripts/setup_env.sh
    source .venv/bin/activate

Run everything from the repository root. Check the setup:

    .venv/bin/python -m pytest -q        # 176 tests

## Data

The corpus is the HuggingFace WebDataset `project-riz/osu-beatmaps`. `huggingface.co` is blocked
from some networks; point `HF_ENDPOINT` at a mirror:

    HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/fetch_corpus.py --count 200

This streams the tar over HTTP and stops once `--count` usable mania-4K charts are saved under
`data/vc4k/samples/` (audio + `.osu` + `meta.json`).

## Train

Training is **whole-song by default**: one sequence per chart, every row with its true prefix.

    .venv/bin/python scripts/train_stage1.py \
        --data data/vc4k/samples --steps 3000 --d-model 96 --band 16 --enc-band 64 \
        --out data/vc4k/out/stage1.pt

Add `--crop` to train on fixed `--n-bars` windows instead (much faster on CPU, but each row loses
its earlier context). Self-attention is **banded and sparse** by default, so whole-song training is
`O(T*(band+bars))` rather than `O(T^2)`; `--attention dense` uses the old full `T x T` masks
for equivalence tests. The audio stem defaults to the ConvNeXt-style `--stem-strides 1,2,2,2`; pass
`4,2,2` for a coarser rate or `""` for the legacy stem. Training is CPU by default; `--device cuda`
(or `--device auto`) uses a GPU, `--amp` adds autocast/GradScaler, and `--accum N` averages N
micro-batches per optimizer step (a padding-free effective batch). Mel is cached under `data/vc4k/mel/`;
checkpoints and the log go to `data/vc4k/out/`. Validation holds out whole beatmapsets, so no song
appears in both splits.

Evaluate a saved checkpoint without retraining:

    .venv/bin/python scripts/train_stage1.py --data data/vc4k/samples \
        --out data/vc4k/out/stage1.pt --eval-only --eval-examples 20

## Inference

Generate a chart for one song from a trained checkpoint (whole-song single pass with the KV cache
by default):

    PYTHONPATH=src .venv/bin/python scripts/generate.py \
        --osu data/vc4k/samples/<setid>_<bid>/<bid>.osu \
        --out data/vc4k/out/chart.osu --osz-dir data/vc4k/out

Add `--crop` to decode non-overlapping `--n-bars` windows instead (faster on CPU). `--difficulty X`
overrides the conditioning value; `--max-windows N` is a quick smoke test with `--crop`. The `.osz`
can be imported into osu! (stable or lazer).

The Stage 0 GOCT reference model is fully separate: see `docs/GOCT-INFERENCE.md` and
`goct/setup_env.sh` (`PYTHONPATH=src .venv-goct/bin/python -m goct.infer --osu ...`).

## Notes

- Generated charts are usable for playtesting but not yet final quality; start with `docs/MODEL-CARD.md`.
- Docs are indexed in `docs/README.md`; curated ablation findings are in `docs/ABLATIONS.md`.
- Before a real server run, read `docs/SERVER-READINESS.md` (status, blockers, checklist).

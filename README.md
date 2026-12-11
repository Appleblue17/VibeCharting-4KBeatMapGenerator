# VibeCharting 4K

Generate osu!mania **4K** beatmaps from audio. The goal is to match or beat existing automatic
charting (Mapperatorinator) on playability and quality, using whatever methods work best. The
technical design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); the current research design is
in [docs/PLAN.md](docs/PLAN.md).

## Status

- **Current model: v5 stage2** (`v5_stage2.pt`, 18.6M parameters). 7D normalized-MSD style,
  whole-song decode, plan authority, inference-side min-gap repair. See
  [docs/VERSIONS.md](docs/VERSIONS.md) and [docs/MODELS.md](docs/MODELS.md).
- **v7** is an archived experiment (8D style, hold ratio); it did not beat v5 stage2 on the
  complete held-out evaluation.
- **Product interface**: `vc4k generate` CLI and a local FastAPI panel; see
  [docs/PRODUCT.md](docs/PRODUCT.md).
- Stage 0 (GOCT reproduction) is historical and lives in `goct/`; it is not part of the current
  model.

## Layout

| Path | What |
|---|---|
| `src/vc4k/` | current model: corpus, timing, tokenizer, audio, dataset, model, train, evaluate |
| `scripts/` | training/generation entry points, diagnostics |
| `src/vc4k/inference.py` | product pipeline: audio/chart input, generation, repair, packaging |
| `src/vc4k/web.py` | local FastAPI panel |
| `configs/` | `v3.toml`, `v4a4_planlevel_events.toml` |
| `docs/` | model card, architecture, plan, issue records, evaluation, HPC |
| `archive/` | retired v1/v2 configs and scripts |
| `goct/` | old Stage 0 reproduction (separate env) |

## Setup

    bash scripts/setup_env.sh
    source .venv/bin/activate
    .venv/bin/python -m pytest -q

## Data

The corpus is the HuggingFace WebDataset `project-riz/osu-beatmaps`. If `huggingface.co` is blocked,
use a mirror:

    HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/fetch_corpus.py --count 200

Usable charts are saved under `data/vc4k/samples/` (`.osu`, audio, `meta.json`). Mel is cached under
`data/vc4k/mel/`; checkpoints go to `data/vc4k/out/`.

## Train

The v3 run is a config:

    .venv/bin/python scripts/train_stage1.py --config configs/v3.toml --device cuda

It trains whole-song sequences (no windowing), warm-starts from `ft_f5_step001500.pt`, and holds
out the fixed 30-song evaluation set with `--exclude-sets`. Training is CPU-capable but the real
run needs one GPU; `--device auto` selects CUDA when available. `--amp` and `--accum N` are in the
config.

Evaluate a checkpoint without retraining:

    .venv/bin/python scripts/train_stage1.py --data data/vc4k/samples \
        --out data/vc4k/out/v3.pt --eval-only --eval-examples 20

## Inference

    PYTHONPATH=src .venv/bin/python scripts/generate.py \
        --osu data/vc4k/samples/<setid>_<bid>/<bid>.osu \
        --ckpt data/vc4k/out/v3.pt --out data/vc4k/out/chart.osu \
        --temperature 1.0 --seed 0 --max-hold-beats 32 --osz-dir data/vc4k/out

Sampling at T=1.0 is the default; greedy argmax collapses to a coarse-grid template. The hold guard
force-closes a hold still open after 32 beats (0 disables). The `.osz` imports into osu! stable or
lazer.

## Docs

Index: [docs/README.md](docs/README.md). Start with the [model card](docs/MODEL-CARD.md) for
generation, or [PLAN.md](docs/PLAN.md) for the current research state.

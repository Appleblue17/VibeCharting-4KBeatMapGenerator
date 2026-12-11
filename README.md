# VibeCharting 4K

Generate osu!mania **4K** beatmaps from audio. The goal is to match or beat existing automatic
charting on playability and quality, using whatever methods work best. The technical design is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); the current plan and report phase are in
[docs/PLAN.md](docs/PLAN.md).

## Status

- **Current model: v5 stage2** (`v5_stage2.pt`, 18.6M parameters). It conditions on osu star,
  a masked 7D normalized-MSD style, and an 8-bar window plan, then decodes the whole song.
  Inference adds a hold guard, same-column min-gap repair, and an early-BAR gate that stops a
  non-empty bar from closing before its second half.
- **Held-out eval15**: star abs 0.43 (signed -0.07, slope 0.95), MSD Overall abs 1.32, hold 0.218,
  `ident_run` 4.13/9, one-hand 2.67/6.5, `rep25` 0.064. A second 15-song split is harder:
  star abs 0.55, MSD abs 1.85. See [docs/v5/EVALUATION.md](docs/v5/EVALUATION.md).
- **Style** is only partially usable: Jumpstream and JackSpeed work across songs; the other five
  dimensions are experimental.
- **v7** (8k charts, 8D style) is archived; it did not beat v5 stage2 on the complete evaluation.
- **Product interface**: `vc4k generate` CLI and a local FastAPI panel; see
  [docs/PRODUCT.md](docs/PRODUCT.md).

## Layout

| Path | What |
|---|---|
| `src/vc4k/v5/` | current model: style/plan conditioning, window features, v5 loss |
| `src/vc4k/v2/` | shared banded encoder/decoder backbone |
| `src/vc4k/` | corpus, timing, tokenizer, audio, dataset, training, evaluation |
| `src/vc4k/inference.py` | product pipeline: audio/chart input, generation, repair, packaging |
| `src/vc4k/cli.py`, `src/vc4k/web.py` | CLI and local FastAPI panel |
| `scripts/v5/` | v5 training, generation, plan/style probes |
| `scripts/hpc/` | cluster jobs, audit and prefix generation |
| `configs/` | `v3.toml`, `v4a4_planlevel_events.toml` (historical) |
| `docs/` | model card, architecture, plan, evaluation, HPC, issue records |
| `archive/`, `goct/` | retired v1/v2 code and the Stage 0 GOCT reproduction |

## Setup

    bash scripts/setup_env.sh
    source .venv/bin/activate
    .venv/bin/python -m pytest -q

## Data

The corpus is the HuggingFace WebDataset `project-riz/osu-beatmaps`. If `huggingface.co` is
blocked, use a mirror:

    HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/fetch_corpus.py --count 200

Usable charts are saved under `data/vc4k/samples/` (`.osu`, audio, `meta.json`). Mel is cached
under `data/vc4k/mel/`; checkpoints go to `data/vc4k/out/`.

The full fetched corpus is about 16,400 charts. v5 used a 1,854-chart subset with 1,500 MSD style
labels and excluded 30 held-out sets; this is a data-scale limitation, not the corpus size.

## Train

v5 stage 1 and stage 2 are launched by:

    PYTHONPATH=src .venv/bin/python scripts/v5/train.py \
      --data-root data/vc4k/samples --cache data/vc4k/mel \
      --style-targets data/vc4k/out/msd_targets.npz \
      --init-ckpt data/vc4k/out/v4a21_census400_step450.pt \
      --out data/vc4k/out/v5_stage1.pt \
      --steps 10000 --accum 4 --lr 5e-5 --band 16 --enc-band 64 \
      --plan-weight 1.0 --plan-teacher-prob 1.0 --plan-dropout 0.1 \
      --align-start 0.1 --align-decay-steps 2000 \
      --style-dim-dropout 0.25 --style-dropout 0.1 \
      --save-every 500 --device cuda

Stage 2 resumes the stage-1 checkpoint, uses `--lr 2e-5`, 1,000 steps, and
`--plan-teacher-prob 1.0 --plan-teacher-final 0.5 --plan-teacher-steps 1000` with
`--align-start 0.02 --align-decay-steps 500`. Exact commands and results are in
[docs/v5/EXPERIMENTS.md](docs/v5/EXPERIMENTS.md).

## Generate

The supported interface is the product CLI:

    PYTHONPATH=src .venv/bin/python -m vc4k generate \
      --audio song.mp3 --bpm 155 --offset-ms 3292 --star 3.46 \
      --out song.osz

Chart mode (reuse timing/audio from a source chart):

    PYTHONPATH=src .venv/bin/python -m vc4k generate \
      --osu map.osu --star 3.46 --out map.osz

The default checkpoint is `exports/models/v5_stage2.pt`; on the V100 pass
`--ckpt /root/vc4k/repo/data/vc4k/out/v5_stage2.pt`. The web panel runs on the V100 and is reached
through an SSH tunnel; see [docs/PRODUCT.md](docs/PRODUCT.md).

## Docs

Index: [docs/README.md](docs/README.md). Start with the [model card](docs/MODEL-CARD.md) to
generate, the [architecture](docs/ARCHITECTURE.md) for the model, or
[docs/v5/EVALUATION.md](docs/v5/EVALUATION.md) for the numbers.

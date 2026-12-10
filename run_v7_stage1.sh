#!/bin/bash
set -euo pipefail
cd /root/vc4k/repo_v7
source /root/miniconda3/bin/activate base
export PYTHONPATH="$PWD/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DATA=/root/autodl-tmp/v6_data/samples
CACHE=/root/autodl-tmp/v6_data/mel
TARGETS="$PWD/v7_targets.npz"
COMMON=(
  --data-root "$DATA" --cache "$CACHE" --style-targets "$TARGETS"
  --style-dims 8 --style-dim-dropout 0.25 --style-dropout 0.2
  --lr 5e-5 --accum 4 --band 16 --enc-band 64 --seed 0
  --plan-weight 1.0 --plan-teacher-prob 1.0 --plan-dropout 0.1
  --device cuda
)

# Phase 1: v5 stage-1 warm start, 2k steps (same as v5_stage1.pt).
python scripts/v5/train.py "${COMMON[@]}" \
  --init-ckpt data/vc4k/out/v4a21_census400_step450.pt \
  --steps 2000 --align-start 0.1 --align-decay-steps 2000 \
  --save-every 500 --out out/v7_stage1_2k.pt

# Phase 2: v5 10k continuation, full-state resume, align effectively 0.
python scripts/v5/train.py "${COMMON[@]}" \
  --resume out/v7_stage1_2k.pt \
  --steps 10000 --align-start 0.01 --align-decay-steps 2000 \
  --save-every 1000 --out out/v7_stage1_8k.pt

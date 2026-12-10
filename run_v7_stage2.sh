#!/bin/bash
set -euo pipefail
cd /root/vc4k/repo_v7
source /root/miniconda3/bin/activate base
export PYTHONPATH="$PWD/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python scripts/v5/train.py \
  --data-root /root/autodl-tmp/v6_data/samples \
  --cache /root/autodl-tmp/v6_data/mel \
  --style-targets "$PWD/v7_targets.npz" \
  --style-dims 8 --style-dim-dropout 0.25 --style-dropout 0.2 \
  --lr 2e-5 --accum 4 --band 16 --enc-band 64 --seed 0 \
  --plan-weight 1.0 --plan-teacher-prob 1.0 \
  --plan-teacher-final 0.5 --plan-teacher-steps 1000 \
  --plan-dropout 0.1 --align-start 0.02 --align-decay-steps 500 \
  --init-ckpt out/v7_stage1_8k_step8000.pt \
  --steps 2000 --save-every 200 \
  --out out/v7_stage2_8k.pt

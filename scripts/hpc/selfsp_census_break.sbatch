#!/bin/bash
# Round 2: fine-tune from v4a15 on the worst prefix per training song, gathered from the v4a15
# and v4a17 censuses. 300 steps, hard negatives stay oversampled.
#SBATCH -p debug
#SBATCH -J vc4k_census_brk
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/census_brk_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/census_brk_%j.err
#SBATCH -n 8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
set -euo pipefail

module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTHONPATH="$PWD/src"

CKPT="data/vc4k/out/v4a15_embed_formal_rep.pt"
PREFIX="$HOME/vc4k_test/census_hard"
OUT="data/vc4k/out/v4a19_census_break.pt"

echo "host=$(hostname) ckpt=$CKPT"
nvidia-smi -L
ls "$PREFIX"/*.npz | wc -l

python scripts/hpc/train_self_prefix.py \
  --ckpt "$CKPT" --prefix-dir "$PREFIX" --out "$OUT" \
  --teacher-data data/vc4k/samples --teacher-cache data/vc4k/mel --teacher-limit 200 \
  --steps 300 --lr 5.0e-5 --slow-lr 1.0e-5 --accum 4 --self-prob 0.7 \
  --self-cuts 8 --plan-free --repeat-weight 1.0 --repeat-song-prob 0.5 \
  --repeat-min-identical 8 --save-every 100 --seed 7 --device cuda

python - "$OUT" <<'PY'
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu")
cfg = c.get("config", {})
print("plan_free", cfg.get("self_prefix_plan_free"), "plan_gain", cfg.get("self_prefix_plan_gain"))
PY
echo "===== census break finetune done ====="

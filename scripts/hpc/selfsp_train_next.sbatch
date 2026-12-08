#!/bin/bash
# Next-run fine-tune: 600 steps from v4a20 on the 400-song hard pool (150 replay + 250 new census),
# plan-free, contrast only on before/entry/inside cuts sampled uniformly.
#SBATCH -p debug
#SBATCH -J vc4k_train400
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/train400_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/train400_%j.err
#SBATCH -n 8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
set -euo pipefail
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTHONPATH="$PWD/src"

CKPT="data/vc4k/out/v4a20_census150.pt"
PREFIX="$HOME/vc4k_test/census_hard400"
OUT="data/vc4k/out/v4a21_census400.pt"

echo "host=$(hostname) ckpt=$CKPT pool=$PREFIX"
nvidia-smi -L
ls "$PREFIX"/*.npz | wc -l

python scripts/hpc/train_self_prefix.py \
  --ckpt "$CKPT" --prefix-dir "$PREFIX" --out "$OUT" \
  --teacher-data data/vc4k/samples --teacher-cache data/vc4k/mel --teacher-limit 1500 \
  --steps 600 --lr 5.0e-5 --slow-lr 1.0e-5 --accum 4 \
  --self-prob 0.75 --self-cuts 8 --plan-free --repeat-weight 1.0 \
  --repeat-song-prob 0.75 --repeat-loop-prob 0.9 \
  --repeat-min-identical 8 --save-every 150 --seed 11 --device cuda

echo "===== train400 done ====="

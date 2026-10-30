#!/bin/bash
# 150-song failure census, 5 seeds, split into three 50-song parts per seed so each task stays
# well under the 29-minute debug limit. Array index = seed * 3 + part.
#SBATCH -p debug
#SBATCH -J vc4k_census150
#SBATCH --array=0-14
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/census150_%A_%a.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/census150_%A_%a.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
set -euo pipefail
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTHONPATH="$PWD/src"

IDX="${SLURM_ARRAY_TASK_ID}"
SEED=$((IDX / 3))
PART=$((IDX % 3))
SONGS=$(cat "$HOME/vc4k_test/census_songs150_part${PART}.txt")
OUT="$HOME/vc4k_test/census150_v4a18/seed${SEED}_part${PART}"
CKPT="data/vc4k/out/v4a18_census.pt"

echo "host=$(hostname) seed=$SEED part=$PART"
nvidia-smi -L
rm -rf "$OUT"
mkdir -p "$OUT"
python scripts/hpc/gen_prefix.py --ckpt "$CKPT" --songs "$SONGS" --count 50 \
  --out-dir "$OUT" --plan-gain 0 --seed "$SEED" --device cuda
N=$(ls "$OUT"/*.npz | wc -l)
echo "census150 seed $SEED part $PART done: $N prefixes"
[ "$N" -ge 40 ] || { echo "too few prefixes: $N" >&2; exit 1; }

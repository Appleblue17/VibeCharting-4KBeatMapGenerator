#!/bin/bash
# 250-song hard-prefix census, all 3 seeds in ONE normal-queue job.
# Do not split a >30-minute run into debug-queue tasks (AGENT-WORKFLOW.md).
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_census250
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/census250_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/census250_%j.err
#SBATCH -n 8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
set -euo pipefail
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTHONPATH="$PWD/src"

CKPT="data/vc4k/out/v4a20_census150.pt"
SONGS=$(tr '\n' ',' < "$HOME/vc4k_test/census250_songs.txt")
[ -n "$SONGS" ] || { echo "empty census song list" >&2; exit 1; }

echo "host=$(hostname) ckpt=$CKPT"
nvidia-smi -L
for SEED in 0 1 2; do
  OUT="$HOME/vc4k_test/census250_v4a20/seed${SEED}"
  echo "===== census seed $SEED -> $OUT ====="
  rm -rf "$OUT"
  mkdir -p "$OUT"
  python scripts/hpc/gen_prefix.py --ckpt "$CKPT" --songs "$SONGS" --count 250 \
    --out-dir "$OUT" --plan-gain 0 --seed "$SEED" --device cuda
  N=$(ls "$OUT"/*.npz | wc -l)
  echo "census250 seed $SEED done: $N prefixes"
  [ "$N" -ge 240 ] || { echo "too few prefixes for seed $SEED: $N" >&2; exit 1; }
done
echo "===== census250 all seeds done ====="

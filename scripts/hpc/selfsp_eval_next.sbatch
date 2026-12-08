#!/bin/bash
# Three-seed evaluation of the next-run checkpoint against v4a20 on the 15-song held-out set.
# Runs all seeds in one normal-queue job; do not split a >30-minute run into debug tasks.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_eval400
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/eval400_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/eval400_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
set -euo pipefail
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTHONPATH="$PWD/src"

BASE_CKPT="data/vc4k/out/v4a20_census150.pt"
TUNED_CKPT="data/vc4k/out/v4a21_census400.pt"
SONGS=$(cat "$HOME/vc4k_test/eval15_songs.txt")
AUDIT="$HOME/mapperatorinator/.venv/bin/python"

echo "host=$(hostname)"
nvidia-smi -L
for SEED in 0 1 2; do
  OUT="$HOME/vc4k_test/v4a21_census400/seed${SEED}"
  echo "===== seed $SEED ====="
  rm -rf "$OUT"
  mkdir -p "$OUT"
  for arm in base trained; do
    if [ "$arm" = base ]; then C="$BASE_CKPT"; else C="$TUNED_CKPT"; fi
    AOUT="$OUT/$arm"
    mkdir -p "$AOUT"
    for song in $SONGS; do
      OSU=$(ls "data/vc4k/samples/$song"/*.osu | head -1)
      mkdir -p "$AOUT/$song"
      echo "--- $arm $song seed $SEED ---"
      python scripts/generate.py --osu "$OSU" --ckpt "$C" \
        --out "$AOUT/$song/pred.osu" --plan-gain 0 --temperature 1.0 --seed "$SEED" \
        --max-hold-beats 32 --device cuda 2>&1 | tail -1
    done
  done
  for arm in base trained; do
    echo "===== 15-song audit $arm seed $SEED ====="
    "$AUDIT" scripts/hpc/audit_compare.py \
      --ours-root "$OUT/$arm" --ours-name pred.osu --songs "$SONGS" 2>&1 | tail -60
  done
done
echo "===== eval400 all seeds done ====="

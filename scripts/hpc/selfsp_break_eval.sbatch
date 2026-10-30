#!/bin/bash
# 8-song, 3-seed eval of the round-2 census fine-tune vs v4a15. One array task per seed so each
# stays under the 29-minute debug limit.
#SBATCH -p debug
#SBATCH -J vc4k_break_eval
#SBATCH --array=0-2
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/break_eval_%A_%a.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/break_eval_%A_%a.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
set -euo pipefail

module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTHONPATH="$PWD/src"

BASE_CKPT="data/vc4k/out/v4a15_embed_formal_rep.pt"
TUNED_CKPT="data/vc4k/out/v4a19_census_break.pt"
SEED="${SLURM_ARRAY_TASK_ID}"
OUT="$HOME/vc4k_test/v4a19_census_break/seed${SEED}"
SONGS="642016_1361219 1347618_2790753 2019520_5130443 1677199_4399292 2163301_4562249 1386965_2864883 1072867_2245375 415886_901049"
AUDIT="$HOME/mapperatorinator/.venv/bin/python"

echo "host=$(hostname) seed=$SEED"
nvidia-smi -L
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
  echo "===== 8-song audit $arm seed $SEED ====="
  "$AUDIT" scripts/hpc/audit_compare.py \
    --ours-root "$OUT/$arm" --ours-name pred.osu --songs "$SONGS" 2>&1 | tail -42
done
echo "===== break eval seed $SEED done ====="

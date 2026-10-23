#!/bin/bash
# v4a.1 A0/A1 evaluation: 3 songs each, plus the rolled-plan causal probe for A1.
# Submit with --dependency=afterany:<train job id>.
#SBATCH -p debug
#SBATCH -J vc4k_v4a1ev
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a1_eval_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a1_eval_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/v4a1"
rm -rf "$OUT"; mkdir -p "$OUT"
SONGS="1677199_4399292 434405_937378 1386965_2864883"

for spec in "1677199_4399292:5.62" "434405_937378:3.37" "1386965_2864883:4.37"; do
  F=${spec%%:*}; D=${spec##*:}
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  for ARM in a0 a1; do
    CKPT=data/vc4k/out/v4a1_$ARM.pt
    [ -f "$CKPT" ] || { echo "missing $CKPT"; continue; }
    mkdir -p "$OUT/$ARM/$F"
    python scripts/generate.py --osu "$OSU" --ckpt "$CKPT" \
      --out "$OUT/$ARM/$F/pred.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
      --device cuda --max-hold-beats 32 --version "v4a1 $ARM" 2>&1 | tail -1
    if [ "$ARM" = "a1" ]; then
      mkdir -p "$OUT/${ARM}_rolled/$F"
      python scripts/generate.py --osu "$OSU" --ckpt "$CKPT" \
        --out "$OUT/${ARM}_rolled/$F/pred.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
        --device cuda --max-hold-beats 32 --plan-mode rolled --version "v4a1 $ARM rolled" 2>&1 | tail -1
    fi
  done
done

echo "================ metrics ================"
for ARM in a0 a1 a1_rolled; do
  echo "---- $ARM ----"
  PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python \
    scripts/hpc/audit_compare.py --ours-root "$OUT/$ARM" --ours-name pred.osu \
    --base-root "$HOME/vc4k_test/v3" --songs "$SONGS" 2>&1
done

echo "================ window tracking ================"
for ARM in a0 a1; do
  echo "---- $ARM ----"
  PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python \
    scripts/hpc/window_density.py --ours-root "$OUT/$ARM" --ours-name pred.osu --songs "$SONGS"
done

echo "================ A1 profile probe ================"
python scripts/hpc/profile_probe.py --ckpt data/vc4k/out/v4a1_a1.pt --count 10 --device cuda 2>&1 | tail -6
echo "================ done ================"

#!/bin/bash
# T=0 (greedy) reference for the same four songs/models/target as gen_review.sbatch.
#SBATCH -p debug
#SBATCH -J vc4k_review0
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/review0_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/review0_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_review_t0"; mkdir -p "$OUT"
for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  for M in formal2 formal; do
    echo "=== $F $M T=0 target=5.0 ==="
    python scripts/generate.py --osu "$OSU" --ckpt "data/vc4k/out/$M.pt" \
      --out "data/vc4k/out/review0_${M}_${F}.osu" --difficulty 5.0 --temperature 0 --seed 0 \
      --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/${M}_${F}_d5_T0.osz"
  done
done
echo "=== produced ==="; ls -la "$OUT"

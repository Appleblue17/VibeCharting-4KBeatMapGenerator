#!/bin/bash
# Generate review .osz for four diverse held-out val songs with the new (formal2) and old (formal)
# checkpoints, all at TARGET difficulty 5.0 (explicit --difficulty override) and T=1.0 sampling.
#SBATCH -p debug
#SBATCH -J vc4k_review
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/review_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/review_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_review"; mkdir -p "$OUT"
TARGET=5.0
for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  for M in formal2 formal; do
    echo "=== $F $M target=$TARGET ==="
    python scripts/generate.py --osu "$OSU" --ckpt "data/vc4k/out/$M.pt" \
      --out "data/vc4k/out/review_${M}_${F}.osu" --difficulty 5.0 --temperature 1.0 --seed 0 \
      --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/${M}_${F}_d5_T1.0.osz"
  done
done
echo "=== produced ==="; ls -la "$OUT"

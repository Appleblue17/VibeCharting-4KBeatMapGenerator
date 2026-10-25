#!/bin/bash
# Temperature sweep on one song (BLACK or WHITE?), formal3, target difficulty 5.0, seed 0.
# T=0.7/0.5/0.3 to see whether lower temperature sharpens the alignment and thins the chart.
#SBATCH -p debug
#SBATCH -J vc4k_lowt
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/lowtemp_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/lowtemp_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_blackwhite"; mkdir -p "$OUT"
F=200552_475385
OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
TARGET=5.0
for T in 1.0 0.7 0.5 0.3; do
  echo "=== $F formal3 target=$TARGET T=$T ==="
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/formal3.pt \
    --out "data/vc4k/out/blk_T${T}.osu" --difficulty 5.0 --temperature "$T" --seed 0 \
    --device cuda --osz-dir "$OUT"
  mv "$OUT/$F.osz" "$OUT/formal3_${F}_d5_T${T}.osz"
done
echo "=== produced osz ==="; ls -la "$OUT"
echo "=== produced osu ==="; ls -la data/vc4k/out/blk_T*.osu
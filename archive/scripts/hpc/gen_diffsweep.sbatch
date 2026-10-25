#!/bin/bash
# Difficulty-input sweep on BLACK or WHITE? (formal3, T=1.0, seed 0). Temperature does not control
# density; the conditioning scalar does (events scale with it), so this targets the star rating.
#SBATCH -p debug
#SBATCH -J vc4k_dsweep
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dsweep_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dsweep_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_difficulty"; mkdir -p "$OUT"
F=200552_475385
OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
for D in 1.0 2.0 3.0 4.0; do
  echo "=== $F formal3 difficulty=$D T=1.0 ==="
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/formal3.pt \
    --out "data/vc4k/out/blk_d${D}.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
    --device cuda --osz-dir "$OUT"
  mv "$OUT/$F.osz" "$OUT/formal3_${F}_d${D}_T1.0.osz"
done
ls -la "$OUT"; ls -la data/vc4k/out/blk_d*.osu
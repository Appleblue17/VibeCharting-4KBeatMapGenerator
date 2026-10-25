#!/bin/bash
# Realize (TV Size): difficulty 2/3/4 at T=1.0 and T=0.7 with formal3, target is old-system rating.
#SBATCH -p debug
#SBATCH -J vc4k_realize
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/realize_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/realize_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_realize"; mkdir -p "$OUT"
F=1192653_2485225
OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
for D in 2.0 3.0 4.0; do
  for T in 0.7 1.0; do
    echo "=== $F formal3 difficulty=$D T=$T ==="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/formal3.pt \
      --out "data/vc4k/out/realize_d${D}_T${T}.osu" --difficulty "$D" --temperature "$T" --seed 0 \
      --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/formal3_realize_d${D}_T${T}.osz"
  done
done
ls -la "$OUT"; ls -la data/vc4k/out/realize_d*.osu
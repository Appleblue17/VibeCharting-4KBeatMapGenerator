#!/bin/bash
# Generate formal4 charts for Digibuprofen (true d5.00) at T=0.5/0.7/1.0, plus inspect the hold
# length distribution (the user sees a long single-column hold in quiet low-difficulty sections).
#SBATCH -p debug
#SBATCH -J vc4k_digi
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/digi_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/digi_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_formal4"; mkdir -p "$OUT"
for F in 1941403_4084392; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json;print(json.load(open('data/vc4k/samples/$F/meta.json'))['difficultyrating'])" 2>/dev/null || echo 5.0)
  for T in 0.5 0.7 1.0; do
    echo "=== $F target=$D T=$T ==="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/formal4.pt \
      --out "data/vc4k/out/formal4_${F}_T${T}.osu" --difficulty "$D" --temperature "$T" --seed 0 \
      --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/formal4_${F}_d${D}_T${T}.osz"
  done
done
echo "================ density + pattern ================"
python scripts/density_report.py data/vc4k/out/formal4_1941403_4084392_T*.osu data/vc4k/samples/1941403_4084392/*.osu
python scripts/pattern_report.py --chart data/vc4k/out/formal4_1941403_4084392_T*.osu

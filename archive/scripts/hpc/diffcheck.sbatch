#!/bin/bash
# Difficulty calibration set: formal3 charts at fixed targets (2/4/6) on four held-out songs of
# different true difficulty, packaged as .osz for the user to measure in osu. Also records the
# dataset difficulty and the model row count so the measured star rating can be compared.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/diffcheck.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_diff
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/diffcheck_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/diffcheck_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_diffcheck"; rm -rf "$OUT"; mkdir -p "$OUT"
SONGS="1326928_3107178 2222380_4821124 788366_1654691 1941403_4084392"
for F in $SONGS; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json;print(json.load(open('data/vc4k/samples/$F/meta.json'))['difficultyrating'])" 2>/dev/null || echo 0)
  echo "$F dataset_d=$D" >> "$OUT/manifest.txt"
  for TARGET in 2.0 4.0 6.0; do
    echo "=== $F target=$TARGET (dataset d=$D) ==="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/formal3.pt \
      --out "data/vc4k/out/diffcheck_${F}_d${TARGET}.osu" --difficulty "$TARGET" --temperature 1.0 \
      --seed 0 --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/${F}_target${TARGET}.osz"
  done
done
echo "=== generated charts ==="
python scripts/density_report.py data/vc4k/out/diffcheck_*.osu
cat "$OUT/manifest.txt"; ls -la "$OUT"
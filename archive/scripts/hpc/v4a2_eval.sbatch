#!/bin/bash
# v4a.1 A2a evaluation: five failure songs, predicted vs rolled plan, stars and window tracking.
#SBATCH -p debug
#SBATCH -J vc4k_v4a2ev
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a2_eval_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a2_eval_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/v4a2"
rm -rf "$OUT"; mkdir -p "$OUT"
SONGS="1677199_4399292 434405_937378 1386965_2864883 2163301_4562249 2170099_4579796"
for spec in "1677199_4399292:5.62" "434405_937378:3.37" "1386965_2864883:4.37" \
            "2163301_4562249:3.75" "2170099_4579796:2.14"; do
  F=${spec%%:*}; D=${spec##*:}
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  for MODE in predicted rolled; do
    mkdir -p "$OUT/$MODE/$F"
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v4a2_a2a.pt \
      --out "$OUT/$MODE/$F/pred.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
      --device cuda --max-hold-beats 32 --plan-mode "$MODE" --version "v4a2 $MODE" 2>&1 | tail -1
  done
done

echo "================ metrics ================"
for MODE in predicted rolled; do
  echo "---- $MODE ----"
  PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python \
    scripts/hpc/audit_compare.py --ours-root "$OUT/$MODE" --ours-name pred.osu \
    --base-root "$HOME/vc4k_test/v3" --songs "$SONGS" 2>&1
done

echo "================ window tracking ================"
for MODE in predicted rolled; do
  echo "---- $MODE ----"
  PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python \
    scripts/hpc/window_density.py --ours-root "$OUT/$MODE" --ours-name pred.osu --songs "$SONGS"
done

echo "================ profile probe ================"
python scripts/hpc/profile_probe.py --ckpt data/vc4k/out/v4a2_a2a.pt --count 10 --device cuda 2>&1 | tail -6
echo "================ done ================"

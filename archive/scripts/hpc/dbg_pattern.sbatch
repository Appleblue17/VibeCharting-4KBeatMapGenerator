#!/bin/bash
# Generate at target 2.0 and 6.0 from the all-data, easy-only and hard-only arms, then print the
# pattern statistics (jack/chord/onset) and density side by side.
#SBATCH -p debug
#SBATCH -J vc4k_pat
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbgpat_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbgpat_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
for CKPT in debug_align dbg_easy dbg_hard; do
  for F in 1326928_3107178 2222380_4821124; do
    OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
    for T in 2.0 6.0; do
      echo "=== $CKPT $F target=$T ==="
      python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/$CKPT.pt \
        --out "data/vc4k/out/pat_${CKPT}_${F}_d${T}.osu" --difficulty "$T" --temperature 1.0 \
        --seed 0 --device cuda
    done
  done
done
echo "================ pattern stats ================"
python scripts/pattern_report.py --chart data/vc4k/out/pat_*.osu
echo "================ density ================"
python scripts/density_report.py data/vc4k/out/pat_*.osu

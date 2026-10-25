#!/bin/bash
# Render the remaining two showcase songs (song 1 done in job 12964444). A shell `while read`
# loop over a file mangled the names, so the list is written out explicitly here.
#SBATCH -p debug
#SBATCH -J vc4k_gen2
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gen2_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gen2_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
mkdir -p "$HOME/vc4k_test/osz"
for F in 1062298_2224393 1211012_2573485; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  echo "=== $F  osu=$OSU ==="
  for T in 0 1.0; do
    echo "--- $F T=$T ---"
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/formal.pt \
      --out "data/vc4k/out/gen_${F}_T${T}.osu" --temperature "$T" --seed 0 \
      --device cuda --osz-dir "$HOME/vc4k_test/osz"
    mv "$HOME/vc4k_test/osz/$F.osz" "$HOME/vc4k_test/osz/${F}_T${T}.osz"
  done
done
echo "=== produced ==="; ls -la "$HOME/vc4k_test/osz/"

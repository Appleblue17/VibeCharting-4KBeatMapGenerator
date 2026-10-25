#!/bin/bash
# Generate the same two songs at T=1.0/0.5 from the stride-6 debug model, then print the density
# table for all three arms together (res_debug_align*, res_debug_stride3*, res_debug_stride6*).
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/res_probe6.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_res6
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/res_probe6_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/res_probe6_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
for F in 200552_475385 1412241_2911240; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  for T in 1.0 0.5; do
    echo "=== stride6 $F T=$T ==="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/debug_stride6.pt \
      --out "data/vc4k/out/res_debug_stride6_${F}_T${T}.osu" --difficulty 5.0 --temperature "$T" \
      --seed 0 --device cuda
  done
done
echo "================ density, all three grids ================"
python scripts/density_report.py data/vc4k/out/res_debug_align_*.osu \
  data/vc4k/out/res_debug_stride3_*.osu data/vc4k/out/res_debug_stride6_*.osu

#!/bin/bash
# Controlled resolution probe: does the finer stride-3 audio grid reduce bursts/jacks at equal
# training? debug_align (stride 8) and debug_stride3 (stride 3) are both d160/3L, 600 steps, seed 0,
# limit 400, same objective. Generate the same songs at the same temperatures and compare density.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/res_probe.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_res
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/res_probe_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/res_probe_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
for CKPT in debug_align debug_stride3; do
  for F in 200552_475385 1412241_2911240; do
    OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
    for T in 1.0 0.5; do
      echo "=== $CKPT $F T=$T ==="
      python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/$CKPT.pt \
        --out "data/vc4k/out/res_${CKPT}_${F}_T${T}.osu" --difficulty 5.0 --temperature "$T" \
        --seed 0 --device cuda
    done
  done
  echo "================ density $CKPT ================"
  python scripts/density_report.py data/vc4k/out/res_${CKPT}_*.osu
done
echo "================ snap safety ================"
python scripts/snap_report.py data/vc4k/out/res_debug_*.osu

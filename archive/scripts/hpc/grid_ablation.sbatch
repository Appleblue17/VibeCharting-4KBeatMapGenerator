#!/bin/bash
# Grid-change ablation on four songs that are neither BLACK/Sthenno nor the difficulty set: the
# stride8/6/3 debug checkpoints (all d160/3L, 600 steps) generate at d5.0 and the burst/jack table
# is printed for each grid.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/grid_ablation.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_grid
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gridabl_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gridabl_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
SONGS="2184265_4616690 2157900_4549168 673492_1425351 557366_1179368"
for CKPT in debug_align debug_stride6 debug_stride3; do
  for F in $SONGS; do
    OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
    echo "=== $CKPT $F ==="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/$CKPT.pt \
      --out "data/vc4k/out/abl_${CKPT}_${F}.osu" --difficulty 5.0 --temperature 1.0 --seed 0 --device cuda
  done
  echo "================ density $CKPT ================"
  python scripts/density_report.py data/vc4k/out/abl_${CKPT}_*.osu
done
echo "================ snap safety ================"
python scripts/snap_report.py data/vc4k/out/abl_*.osu
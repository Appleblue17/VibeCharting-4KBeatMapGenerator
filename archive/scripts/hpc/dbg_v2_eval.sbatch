#!/bin/bash
# Per-bar energy correlation for v2 (banded) vs the dense controls.
#SBATCH -p debug
#SBATCH -J vc4k_v2eval
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v2eval_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v2eval_%j.err
#SBATCH -n 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
python scripts/audio_alignment_report.py \
  v2=data/vc4k/out/dbg_v2.pt \
  v2ctrl=data/vc4k/out/dbg_v2ctrl.pt \
  joint15=data/vc4k/out/dbg_joint15.pt \
  --charts 8 --limit 4000 --seed 0 --top-n 10000 --rank-by playcount \
  --temperature 1.0 --device cuda --swap

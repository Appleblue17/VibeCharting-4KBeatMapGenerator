#!/bin/bash
# Acceptance for the no-loss control next to 15k and tail600.
#SBATCH -p debug
#SBATCH -J vc4k_ceval
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrl_eval_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrl_eval_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"
python scripts/audio_alignment_report.py \
  formal4_15k=data/vc4k/out/formal4_15000.pt \
  ctrl600=data/vc4k/out/dbg_ctrl.pt \
  tail600=data/vc4k/out/dbg_tail_dbg.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 \
  --device cuda --swap
echo "================ done ================"

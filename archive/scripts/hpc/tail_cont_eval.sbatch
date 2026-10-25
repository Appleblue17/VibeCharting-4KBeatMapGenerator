#!/bin/bash
# Held-out acceptance for the 1200-step tail model next to 15k / tail600.
#SBATCH -p debug
#SBATCH -J vc4k_teval2
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_eval2_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_eval2_%j.err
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
  tail600=data/vc4k/out/dbg_tail_dbg.pt \
  tail1200=data/vc4k/out/dbg_tail1200.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 \
  --device cuda --swap
echo "================ done ================"

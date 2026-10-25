#!/bin/bash
# Held-out acceptance (audio alignment + swap) for the 600-step tail model vs 15k and 21k.
#SBATCH -p debug
#SBATCH -J vc4k_teval
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_eval_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_eval_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/audio_alignment_report.py \
  formal4_15k=data/vc4k/out/formal4_15000.pt \
  formal4_21k=data/vc4k/out/formal4.pt \
  tail600=data/vc4k/out/dbg_tail_dbg.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 \
  --device cuda --swap
echo "================ done ================"

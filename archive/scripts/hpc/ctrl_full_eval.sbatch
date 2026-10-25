#!/bin/bash
# One acceptance pass over 15k / 21k / ctrl15full / ctrl21full.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_cfeval
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrlfull_eval_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrlfull_eval_%j.err
#SBATCH -n 8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/audio_alignment_report.py \
  formal4_15k=data/vc4k/out/formal4_15000.pt \
  formal4_21k=data/vc4k/out/formal4.pt \
  ctrl15full=data/vc4k/out/ctrl15full.pt \
  ctrl21full=data/vc4k/out/ctrl21full.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 \
  --device cuda --swap
echo "================ done ================"

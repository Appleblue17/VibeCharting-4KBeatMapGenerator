#!/bin/bash
# Train the dbg_easy difficulty arm (configs/dbg_easy.toml).
#SBATCH -p debug
#SBATCH -J vc4k_deasy
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_easy_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_easy_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/train_stage1.py --config configs/dbg_easy.toml --device cuda

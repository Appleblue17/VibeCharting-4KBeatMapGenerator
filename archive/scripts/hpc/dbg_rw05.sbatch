#!/bin/bash
#SBATCH -p debug
#SBATCH -J vc4k_drw05
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_rw05_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_rw05_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/train_stage1.py --config configs/dbg_rw05.toml --device cuda

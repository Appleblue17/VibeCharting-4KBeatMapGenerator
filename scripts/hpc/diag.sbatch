#!/bin/bash
#SBATCH -p debug
#SBATCH -J vc4k_diag2
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/diag2_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/diag2_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname) python=$(python -V 2>&1)"; nvidia-smi -L
python scripts/diagnose_stage1.py --out data/vc4k/out/first.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --limit 5000 --seed 0 \
  --examples 8 --split both --d-model 256 --layers 4 --conv-stride 8 \
  --stem-strides 1,2,2,2 --max-enc-tokens 12288 --device cuda

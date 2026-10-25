#!/bin/bash
#SBATCH -p debug
#SBATCH -J vc4k_rows3
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/rows3_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/rows3_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/diagnose_stage1.py --out data/vc4k/out/abl3_fix.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --limit 400 --seed 0 \
  --examples 4 --split val --max-enc-tokens 8192 --stem-strides 1,2,2,2 --device cuda

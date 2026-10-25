#!/bin/bash
# Clean (shuffled) evaluation of formal.pt. The training run had no --limit, so its final eval took
# the first 12 val charts in sorted order = only 2 songs. --limit 16400 --seed 0 restores the
# shuffle (the diagnostic only materialises --examples charts, so this is fast).
#SBATCH -p debug
#SBATCH -J vc4k_feval
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/feval_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/feval_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/diagnose_stage1.py --out data/vc4k/out/formal.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --cached-only \
  --limit 16400 --seed 0 --examples 6 --split val \
  --max-enc-tokens 12288 --stem-strides 1,2,2,2 --device cuda \
  --temperature-sweep 0,1.0

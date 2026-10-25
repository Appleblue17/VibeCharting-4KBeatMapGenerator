#!/bin/bash
# Loss-weighting ablation. Submit one job per weighting config:
#   sbatch --export=ALL,CFG=none scripts/hpc/ablation.sbatch
#   sbatch --export=ALL,CFG=sqrt scripts/hpc/ablation.sbatch
#   sbatch --export=ALL,CFG=inv  scripts/hpc/ablation.sbatch
#SBATCH -p debug
#SBATCH -J vc4k_abl
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/abl_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/abl_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname) config=${CFG} python=$(python -V 2>&1)"; nvidia-smi -L
python scripts/train_stage1.py --data data/vc4k/samples --cache data/vc4k/mel \
  --out "data/vc4k/out/abl_${CFG}.pt" --limit 400 --seed 0 --steps 400 \
  --d-model 160 --layers 3 --band 16 --enc-band 64 --conv-stride 8 --stem-strides 1,2,2,2 \
  --device cuda --amp --accum 4 --max-enc-tokens 8192 --dropout 0.1 --lr 3e-4 \
  --log-every 50 --save-every 200 --val-every 200 --val-loss-examples 4 --eval-examples 8 \
  --state-weighting "${CFG}" --head-weighting "${CFG}"

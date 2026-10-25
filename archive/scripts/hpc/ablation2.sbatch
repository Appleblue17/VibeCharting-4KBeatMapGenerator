#!/bin/bash
# Corrected loss-weighting ablation, 3x longer than the first one. The first run collapsed under
# 'inv' because inverse-frequency weighting pushed EOS (one token per song) to the clip; BAR/EOS now
# stay at 1 and only POS values are weighted. Submit:
#   sbatch --export=ALL,CFG=none,STATE=none,HEAD=none scripts/hpc/ablation2.sbatch
#   sbatch --export=ALL,CFG=state,STATE=sqrt,HEAD=none scripts/hpc/ablation2.sbatch
#   sbatch --export=ALL,CFG=both,STATE=sqrt,HEAD=sqrt scripts/hpc/ablation2.sbatch
#SBATCH -p debug
#SBATCH -J vc4k_abl2
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/abl2_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/abl2_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname) config=${CFG} state=${STATE} head=${HEAD} python=$(python -V 2>&1)"
nvidia-smi -L
python scripts/train_stage1.py --data data/vc4k/samples --cache data/vc4k/mel \
  --out "data/vc4k/out/abl2_${CFG}.pt" --limit 400 --seed 0 --steps 1200 \
  --d-model 160 --layers 3 --band 16 --enc-band 64 --conv-stride 8 --stem-strides 1,2,2,2 \
  --device cuda --amp --accum 4 --max-enc-tokens 8192 --dropout 0.1 --lr 3e-4 \
  --log-every 100 --save-every 400 --val-every 400 --val-loss-examples 4 --eval-examples 8 \
  --state-weighting "${STATE}" --head-weighting "${HEAD}"

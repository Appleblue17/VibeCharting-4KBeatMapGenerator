#!/bin/bash
# Template: first Stage-1 training run on the HPC (A800). Submit with
#   scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/train.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_train
#SBATCH -o %x_%j.out
#SBATCH -e %x_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname) python=$(python -V 2>&1)"; nvidia-smi -L
python scripts/train_stage1.py --data data/vc4k/samples --cache data/vc4k/mel \
  --out data/vc4k/out/first.pt --limit 5000 --seed 0 --steps 8000 --d-model 256 --layers 4 \
  --band 16 --enc-band 64 --conv-stride 8 --stem-strides 1,2,2,2 \
  --device cuda --amp --accum 8 --max-enc-tokens 12288 --dropout 0.1 \
  --lr 3e-4 --log-every 25 --save-every 200 \
  --val-loss-examples 8 --val-every 500 --eval-examples 8

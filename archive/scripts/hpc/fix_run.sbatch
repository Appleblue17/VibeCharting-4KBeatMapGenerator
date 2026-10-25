#!/bin/bash
# Train with the column-identity fix and immediately diagnose it, so the numbers line up with the
# abl2_none baseline (limit 400, seed 0, 1200 steps, d_model 160, 3 layers).
#SBATCH -p debug
#SBATCH -J vc4k_fix
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/fix_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/fix_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/train_stage1.py --data data/vc4k/samples --cache data/vc4k/mel \
  --out data/vc4k/out/abl3_fix.pt --limit 400 --seed 0 --steps 1200 \
  --d-model 160 --layers 3 --band 16 --enc-band 64 --conv-stride 8 --stem-strides 1,2,2,2 \
  --device cuda --amp --accum 4 --max-enc-tokens 8192 --dropout 0.1 --lr 3e-4 \
  --log-every 100 --save-every 400 --val-every 400 --val-loss-examples 4 \
  --eval-examples 8 --eval-fixed-length
echo "================ diagnostic ================"
python scripts/diagnose_stage1.py --out data/vc4k/out/abl3_fix.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --limit 400 --seed 0 \
  --examples 4 --split val --max-enc-tokens 8192 --stem-strides 1,2,2,2 --device cuda \
  --difficulty-sweep 1,3,5,7

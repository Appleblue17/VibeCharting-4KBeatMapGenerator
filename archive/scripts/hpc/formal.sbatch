#!/bin/bash
# Formal Stage-1 run on the EOS-less fixed-length schema (fixed-length decode, closing BAR,
# sampled eval). Data: every chart that already has a cached mel (~9.6k); --cached-only writes no
# new mel (the shared disk is 95% full). Config is the proven d256/4L size with ~2.4x the data and
# ~2.5x the steps of the failed pilot 12939189.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_formal
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/formal_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/formal_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/train_stage1.py --data data/vc4k/samples --cache data/vc4k/mel \
  --out data/vc4k/out/formal.pt --cached-only --seed 0 --steps 20000 \
  --d-model 256 --layers 4 --band 16 --enc-band 64 --conv-stride 8 --stem-strides 1,2,2,2 \
  --device cuda --amp --accum 8 --max-enc-tokens 12288 --dropout 0.1 --lr 3e-4 \
  --log-every 25 --save-every 500 --val-every 500 --val-loss-examples 8 \
  --eval-examples 12 --eval-temperature 1.0
echo "================ diagnostic ================"
python scripts/diagnose_stage1.py --out data/vc4k/out/formal.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --cached-only \
  --examples 4 --split val --max-enc-tokens 12288 --stem-strides 1,2,2,2 --device cuda \
  --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7

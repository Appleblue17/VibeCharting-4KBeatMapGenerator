#!/bin/bash
# Formal 5: full-scale v2 run (banded cross-attention +/-32, audio-only encoder, joint head, no
# align loss), same data recipe as formal4. Config is configs/formal5.toml.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/formal5.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_formal5
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/formal5_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/formal5_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ train ================"
python scripts/train_stage1.py --config configs/formal5.toml --device cuda
echo "================ diagnostic (held-out split) ================"
python scripts/diagnose_stage1.py --out data/vc4k/out/formal5.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --cached-only --limit 16400 --seed 0 \
  --examples 12 --split val --max-enc-tokens 16000 --max-tokens 16384 --stem-strides 1,2,2,2 \
  --device cuda --temperature-sweep 0,1.0
echo "================ done ================"

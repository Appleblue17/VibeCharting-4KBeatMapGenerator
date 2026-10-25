#!/bin/bash
# One arm of the factored-head objective ablation: train with the config, then diagnose.
# Usage:
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/ablation3.sbatch configs/abl_control.toml data/vc4k/out/abl_control.pt'
#SBATCH -p debug
#SBATCH -J vc4k_abl3
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/abl3_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/abl3_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname) config=$1 out=$2"; nvidia-smi -L
echo "================ train ================"
python scripts/train_stage1.py --config "$1" --device cuda --out "$2"
echo "================ diagnostic ================"
python scripts/diagnose_stage1.py --out "$2" \
  --data data/vc4k/samples --cache data/vc4k/mel --cached-only --limit 400 --seed 0 \
  --examples 3 --split val --max-enc-tokens 8192 --stem-strides 1,2,2,2 --device cuda \
  --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7

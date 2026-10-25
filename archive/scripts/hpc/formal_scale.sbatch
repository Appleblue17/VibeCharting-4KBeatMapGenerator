#!/bin/bash
# One-off run for configs/abl_scale_single.toml (ISS-24 scale ablation). Does not overwrite formal.pt.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/formal_scale.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_scale
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/scale_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/scale_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ train ================"
python scripts/train_stage1.py --config configs/abl_scale_single.toml --device cuda
echo "================ diagnostic ================"
python scripts/diagnose_stage1.py --out data/vc4k/out/formal_single_scale.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --cached-only --limit 16400 --seed 0 \
  --examples 4 --split val --max-enc-tokens 12288 --stem-strides 1,2,2,2 --device cuda \
  --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7

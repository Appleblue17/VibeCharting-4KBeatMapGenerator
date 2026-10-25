#!/bin/bash
# Stride-6 debug arm (configs/stride6_debug.toml): 600 steps, then probe and F1.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/stride6_debug.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_s6dbg
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/stride6_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/stride6_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/train_stage1.py --config configs/stride6_debug.toml --device cuda
echo "================ attention probe ================"
python scripts/probe_attention.py data/vc4k/out/debug_stride6.pt --band 16 --enc-band 80
echo "================ onset/event F1 ================"
python scripts/onset_compare.py stride6=data/vc4k/out/debug_stride6.pt --charts 4 --temperatures 0,1.0 \
  --limit 400 --seed 0 --band 16 --enc-band 80

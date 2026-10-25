#!/bin/bash
# ISS-27 debug run on the debug partition: train the alignment-fix objective, then probe the
# checkpoint's cross-attention with the same script that produced the baseline numbers
# (formal2: entropy 0.879, near-mass 0.001, |att-true| 134.6 beats, corr +0.10).
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/debug_align.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_align
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/debug_align_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/debug_align_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ train (ISS-27 objective) ================"
python scripts/train_stage1.py --config configs/debug_align.toml --device cuda
echo "================ attention probe ================"
python scripts/probe_attention.py data/vc4k/out/debug_align.pt
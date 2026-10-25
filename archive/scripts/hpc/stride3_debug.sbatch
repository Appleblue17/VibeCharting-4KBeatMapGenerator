#!/bin/bash
# Debug arm for the stride-3 (1/64-note) grid: train 600 steps, then probe attention and score
# onset/event F1 against the stride-8 debug objective.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/stride3_debug.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_s3dbg
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/stride3_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/stride3_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ train (stride 3) ================"
python scripts/train_stage1.py --config configs/stride3_debug.toml --device cuda
echo "================ attention probe ================"
python scripts/probe_attention.py data/vc4k/out/debug_stride3.pt --band 16 --enc-band 160
echo "================ onset/event F1 ================"
python scripts/onset_compare.py stride3=data/vc4k/out/debug_stride3.pt --charts 4 --temperatures 0,1.0 \
  --limit 400 --seed 0 --band 16 --enc-band 160

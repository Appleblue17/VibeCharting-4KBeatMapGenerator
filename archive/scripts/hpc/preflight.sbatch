#!/bin/bash
# Pre-flight before the formal run: measure peak GPU memory at formal scale, then score the baseline
# and the ISS-27 debug checkpoint on the audio-alignment acceptance metrics.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/preflight.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_pre
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/preflight_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/preflight_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ memory estimate (formal d256/4L, align on) ================"
python data/vc4k/probe/mem_estimate.py
echo "================ audio alignment report ================"
python scripts/audio_alignment_report.py base=data/vc4k/out/formal2.pt align=data/vc4k/out/debug_align.pt \
  --charts 4 --limit 16400 --seed 0 --temperature 1.0 --device cuda
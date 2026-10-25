#!/bin/bash
# Confirm formal3: attention probe (teacher + generated, with signed/future-past mass) and the
# acceptance/swap report on 8 charts for formal2 vs formal3.
#SBATCH -p debug
#SBATCH -J vc4k_conf
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/confirm3_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/confirm3_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ attention probe teacher-forced ================"
python scripts/probe_attention.py data/vc4k/out/formal3.pt
echo "================ attention probe generated T=1.0 ================"
python scripts/probe_attention.py data/vc4k/out/formal3.pt --generate --temperature 1.0
echo "================ attention probe generated T=0 ================"
python scripts/probe_attention.py data/vc4k/out/formal3.pt --generate --temperature 0.0
echo "================ acceptance + swap, 8 charts ================"
python scripts/audio_alignment_report.py base=data/vc4k/out/formal2.pt align=data/vc4k/out/formal3.pt \
  --charts 8 --limit 16400 --seed 0 --temperature 1.0 --device cuda --swap
#!/bin/bash
# Teacher-forced state-distribution probe: is v2's pair-alternation a genuine predictive bias or a
# self-conditioning (exposure) effect? Compares formal4 (independent head) and formal5 (joint head)
# on the same held-out charts, at several temperatures. Short debug run.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/probe_bias.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_bias
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/bias_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/bias_%j.err
#SBATCH -n 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/probe_state_bias.py \
  formal4=data/vc4k/out/formal4.pt \
  formal5=data/vc4k/out/formal5.pt \
  --charts 8 --limit 10000 --top-n 10000 --rank-by playcount --seed 0 \
  --device cuda --temperatures 0.5,0.7,1.0,1.3,1.6,2.0
echo "================ done ================"

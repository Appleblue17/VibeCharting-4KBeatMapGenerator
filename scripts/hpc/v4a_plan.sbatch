#!/bin/bash
# v4a formal: 3000-step plan-profile fine-tune from v3.pt on the full 16,400-chart corpus.
# Parameters are chosen from the v4a_plan_dbg array first; this script carries the current best
# (W8, lambda 1.0) and can be overridden with --plan-weight / --plan-window-bars at submit time.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/v4a_plan.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_v4a
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

echo "================ 3000-step fine-tune ================"
python scripts/train_stage1.py --config configs/v4a_plan.toml --device cuda

echo "================ profile probe ================"
python scripts/hpc/profile_probe.py --ckpt data/vc4k/out/v4a_plan.pt --count 30 --device cuda

echo "================ checkpoints ================"
ls -la data/vc4k/out/v4a_plan*.pt
echo "================ done ================"

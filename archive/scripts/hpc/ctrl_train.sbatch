#!/bin/bash
# Control for the tail-loss experiment: identical 600-step/limit-4000 fine-tune from 15k, but with
# NO extra loss (--tail-weight 0). Compared against dbg_tail_dbg.pt (same recipe + tail loss).
#SBATCH -p debug
#SBATCH -J vc4k_ctrl
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrl_train_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrl_train_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/train_stage1.py --config configs/dbg_tail15.toml --device cuda \
  --tail-weight 0.0 --steps 600 --limit 4000 --out data/vc4k/out/dbg_ctrl.pt \
  --log-every 50 --save-every 300 --val-every 0
echo "================ done ================"

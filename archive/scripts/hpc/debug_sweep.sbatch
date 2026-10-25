#!/bin/bash
# Diagnostics-only sweep runner: train one arm (optional) then probe its cross-attention three ways
# (teacher-forced reference, and teacher-forced on its own generated prefix at T=0 and T=1.0, which
# reproduces the free-running attention exactly).
#   sbatch scripts/hpc/debug_sweep.sbatch configs/dbg_aonly.toml data/vc4k/out/dbg_aonly.pt 1
#   sbatch scripts/hpc/debug_sweep.sbatch configs/debug_align.toml data/vc4k/out/debug_align.pt 0
#SBATCH -p debug
#SBATCH -J vc4k_dsw
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/debug_sweep_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/debug_sweep_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
CFG="$1"; CKPT="$2"; TRAIN="${3:-1}"
echo "config=$CFG checkpoint=$CKPT train=$TRAIN"
if [ "$TRAIN" = "1" ]; then
  echo "================ train $CFG ================"
  python scripts/train_stage1.py --config "$CFG" --device cuda
fi
echo "================ probe teacher-forced ================"
python scripts/probe_attention.py "$CKPT"
echo "================ probe generated prefix T=1.0 ================"
python scripts/probe_attention.py "$CKPT" --generate --temperature 1.0
echo "================ probe generated prefix T=0 (greedy) ================"
python scripts/probe_attention.py "$CKPT" --generate --temperature 0.0
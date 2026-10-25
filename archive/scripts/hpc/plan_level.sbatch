#!/bin/bash
# v4a.4 step 1: calibrate the plan head's chart-level density on frozen v3 features.
#SBATCH -p debug
#SBATCH -J vc4k_planlv
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/plan_level_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/plan_level_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
SONGS="1677199_4399292,434405_937378,1386965_2864883,2163301_4562249,2170099_4579796,1557840_3182325,1984411_4121559,1359424_3618014"
echo "===== train plan head (frozen v3) ====="
python scripts/train_stage1.py --config configs/v4a4_planlevel.toml --device cuda
echo "===== level: v4a head (reference) ====="
python scripts/hpc/plan_level_probe.py --ckpt data/vc4k/out/v4a_plan.pt --songs "$SONGS" --device cuda
echo "===== level: v4a.4 head ====="
python scripts/hpc/plan_level_probe.py --ckpt data/vc4k/out/v4a4_planlevel_gc2.pt --songs "$SONGS" --device cuda
echo "================ done ================"

#!/bin/bash
# v4a.3 T1-lite: does a model-sampled prefix drift, and how good is the plan song-level target?
#SBATCH -p debug
#SBATCH -J vc4k_selfpre
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/self_prefix_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/self_prefix_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
SONGS="1677199_4399292,434405_937378,2170099_4579796"
echo "===== v4a (plan) ====="
python scripts/hpc/self_prefix_probe.py --ckpt data/vc4k/out/v4a_plan.pt --songs "$SONGS" --device cuda
echo "===== v3 (no plan) ====="
python scripts/hpc/self_prefix_probe.py --ckpt data/vc4k/out/v3.pt --songs "$SONGS" --device cuda
echo "================ done ================"

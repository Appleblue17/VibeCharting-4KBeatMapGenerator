#!/bin/bash
# v4a.1 A2a: A1 (logit bias) + moment-matching loss, 200 steps from v3 on the same subset.
#SBATCH -p debug
#SBATCH -J vc4k_v4a2tr
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a2_train_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a2_train_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/train_stage1.py --config configs/v4a2_a2a.toml --device cuda
python - <<'PY'
import torch
ck = torch.load("data/vc4k/out/v4a2_a2a.pt", map_location="cpu")
print("scale", ck["state_dict"]["plan_bias_scale"].tolist())
PY
echo "================ done ================"

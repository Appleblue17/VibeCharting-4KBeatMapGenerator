#!/bin/bash
# v4a.1 A0 vs A1: 200-step fine-tunes from v3 on the same 300-chart subset.
#   task 0 = A0, no plan head (true control)
#   task 1 = A1, plan head + logit-aligned bias, no extra loss
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/v4a1_train.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_v4a1tr
#SBATCH --array=0-1
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a1_train_%A_%a.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a1_train_%A_%a.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID"; nvidia-smi -L
case "$SLURM_ARRAY_TASK_ID" in
  0) CFG=configs/v4a1_a0.toml ;;
  1) CFG=configs/v4a1_a1.toml ;;
esac
echo "config $CFG"
python scripts/train_stage1.py --config "$CFG" --device cuda
python - "$CFG" <<'PY'
import sys, tomllib, torch
cfg = tomllib.load(open(sys.argv[1], "rb"))
ck = torch.load(cfg["out"], map_location="cpu")
st = ck["state_dict"]
print("out", cfg["out"], "plan", cfg["plan_window_bars"], cfg["plan_inject"],
      "keys", sorted(k for k in st if k.startswith("plan")))
if "plan_bias_scale" in st:
    print("bias scale", st["plan_bias_scale"].tolist())
PY
echo "================ done ================"

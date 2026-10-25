#!/bin/bash
# v4a debug sweep: five 400-step plan-profile arms from v3.pt on a 300-chart debug subset.
#   task 0 lambda 0.5 | 1 lambda 1.0 (W8) | 2 lambda 2.0 | 3 W4 | 4 W16
# Each arm trains, then runs the profile probe so "is the plan learned?" is answered in-job.
# Submit (all five together): scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/v4a_plan_dbg.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_v4adbg
#SBATCH --array=0-4
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4adbg_%A_%a.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4adbg_%A_%a.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID"; nvidia-smi -L

case "$SLURM_ARRAY_TASK_ID" in
  0) CFG=configs/v4a_plan_l05.toml; OUT=data/vc4k/out/v4a_plan_l05.pt ;;
  1) CFG=configs/v4a_plan_dbg.toml; OUT=data/vc4k/out/v4a_plan_dbg.pt ;;
  2) CFG=configs/v4a_plan_l20.toml; OUT=data/vc4k/out/v4a_plan_l20.pt ;;
  3) CFG=configs/v4a_plan_w04.toml; OUT=data/vc4k/out/v4a_plan_w04.pt ;;
  4) CFG=configs/v4a_plan_w16.toml; OUT=data/vc4k/out/v4a_plan_w16.pt ;;
esac
echo "config $CFG -> $OUT"

python scripts/train_stage1.py --config "$CFG" --device cuda --limit 300

echo "================ profile probe ================"
python scripts/hpc/profile_probe.py --ckpt "$OUT" --count 20 --device cuda

echo "================ checkpoint summary ================"
python - "$OUT" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu")
cfg = ck["config"]
print("steps", cfg.get("steps"), "lambda", cfg.get("plan_weight"),
      "W", cfg.get("plan_window_bars"), "teacher_steps", cfg.get("plan_teacher_steps"))
print("plan_proj |W|", float(ck["state_dict"]["plan_proj.weight"].abs().sum()))
print("params", sum(v.numel() for v in ck["state_dict"].values()))
PY
echo "================ done ================"

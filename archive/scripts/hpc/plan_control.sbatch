#!/bin/bash
# v4a.4 step 2: closed-loop row control to the plan head's row target, then star audit.
#SBATCH -p debug
#SBATCH -J vc4k_planctl
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/plan_control_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/plan_control_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/v4a4_ctl"
rm -rf "$OUT"; mkdir -p "$OUT"
SONGS="1677199_4399292,434405_937378,1386965_2864883,2170099_4579796"
SONGS_AUDIT=$(echo "$SONGS" | tr "," " ")
echo "===== plan-target row control ====="
python scripts/hpc/plan_control.py --ckpt data/vc4k/out/v4a4_planlevel_gc.pt --songs "$SONGS" --out-root "$OUT" --device cuda
echo "================ stars: uncontrolled ================"
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/audit_compare.py --ours-root "$OUT/b0" --ours-name pred.osu --base-root "$HOME/vc4k_test/v3" --songs "$SONGS_AUDIT" 2>&1
echo "================ stars: plan-row controlled ================"
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/audit_compare.py --ours-root "$OUT/final" --ours-name pred.osu --base-root "$HOME/vc4k_test/v3" --songs "$SONGS_AUDIT" 2>&1
echo "================ done ================"

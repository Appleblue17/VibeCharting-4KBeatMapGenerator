#!/bin/bash
# v4a plan intervention: does the decoder actually use the plan vector, and is the residual star
# error a plan-head bias or a decoder limit? Three failing songs x five plan modes.
#   predicted (normal) | zero | mean (global mean broadcast) | rolled (windows shifted by one) |
#   oracle (the human profile)
# If oracle moves rows/bar toward the human, the decoder uses the plan and the head is the
# bottleneck. If rolled == predicted, the decoder ignores the per-window content.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/v4a_plan_intervention.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_v4aplan
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a_planmode_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a_planmode_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

python - <<'PY'
import torch
ck = torch.load("data/vc4k/out/v4a_plan.pt", map_location="cpu")
st = ck["state_dict"]
print("plan_proj |W| {:.4f}  |b| {:.4f}".format(
    float(st["plan_proj.weight"].abs().sum()), float(st["plan_proj.bias"].abs().sum())))
PY

OUT="$HOME/vc4k_test/v4a_modes"
rm -rf "$OUT"; mkdir -p "$OUT"
SONGS="1677199_4399292 434405_937378 1386965_2864883"
for spec in "1677199_4399292:5.62" "434405_937378:3.37" "1386965_2864883:4.37"; do
  F=${spec%%:*}; D=${spec##*:}
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  for MODE in predicted zero mean rolled oracle; do
    mkdir -p "$OUT/$MODE/$F"
    echo "== $MODE $F d=$D =="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v4a_plan.pt \
      --out "$OUT/$MODE/$F/v4a.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
      --device cuda --max-hold-beats 32 --plan-mode "$MODE" --version "v4a $MODE" 2>&1 | tail -1
  done
done

echo "================ metrics ================"
for MODE in predicted zero mean rolled oracle; do
  echo "---- $MODE ----"
  PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python \
    scripts/hpc/audit_compare.py --ours-root "$OUT/$MODE" --base-root "$HOME/vc4k_test/v3" \
    --songs "$SONGS" 2>&1 | grep -E "^(base|ours) |song |1677199|434405|1386965"
done
echo "================ done ================"

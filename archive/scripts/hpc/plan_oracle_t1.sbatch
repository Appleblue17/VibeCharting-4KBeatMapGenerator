#!/bin/bash
# v4a.4 oracle coupling at the operating temperature (T=1): the zero-plan arm is the v3 control.
#SBATCH -p debug
#SBATCH -J vc4k_orc1
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/plan_oracle_t1_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/plan_oracle_t1_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
SONGS="1677199_4399292 434405_937378 2170099_4579796"
OUT="$HOME/vc4k_test/v4a4_oracle_t1"
rm -rf "$OUT"; mkdir -p "$OUT"
for ARM in zero centred_abs predicted_abs; do
  mkdir -p "$OUT/$ARM"
  for spec in "1677199_4399292:5.62" "434405_937378:3.37" "2170099_4579796:2.14"; do
    F=${spec%%:*}; D=${spec##*:}
    OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
    mkdir -p "$OUT/$ARM/$F"
    case "$ARM" in
      zero) MODE="--plan-mode zero"; CENTRE="--plan-centre" ;;
      centred_abs) MODE="--plan-mode oracle"; CENTRE="--plan-centre" ;;
      predicted_abs) MODE="--plan-mode predicted"; CENTRE="--no-plan-centre" ;;
    esac
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v4a4_planlevel_events.pt \
      --out "$OUT/$ARM/$F/pred.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda \
      --max-hold-beats 32 $MODE $CENTRE 2>&1 | tail -1
  done
  echo "===== $ARM ====="
  PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/audit_compare.py \
    --ours-root "$OUT/$ARM" --ours-name pred.osu --base-root "$HOME/vc4k_test/v3" --songs "$SONGS" 2>&1
done
echo "===== window shape: predicted_abs vs human ====="
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/window_density.py \
  --ours-root "$OUT/predicted_abs" --ours-name pred.osu --songs "$SONGS" 2>&1 | tail -3
echo "================ done ================"

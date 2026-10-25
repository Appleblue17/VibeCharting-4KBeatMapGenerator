#!/bin/bash
# v4a.6 target-rate struct blend: does the plan now set the row rate?
# Orcale gold plan, centred state channels, small state gains, T=1, 3 songs.
#SBATCH -p i64m1tga40u
#SBATCH -J vc4k_blend
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/plan_blend_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/plan_blend_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
SONGS="1677199_4399292 434405_937378 2170099_4579796"
OUT="$HOME/vc4k_test/v4a6_blend"
rm -rf "$OUT"; mkdir -p "$OUT"
for ARM in b100 b050; do
  case "$ARM" in
    b100) BLEND=1.0 ;;
    b050) BLEND=0.5 ;;
  esac
  mkdir -p "$OUT/$ARM"
  for spec in "1677199_4399292:5.62" "434405_937378:3.37" "2170099_4579796:2.14"; do
    F=${spec%%:*}; D=${spec##*:}
    OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
    mkdir -p "$OUT/$ARM/$F"
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v4a4_planlevel_events.pt \
      --out "$OUT/$ARM/$F/pred.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda \
      --max-hold-beats 32 --plan-mode oracle --plan-centre \
      --plan-struct-blend "$BLEND" --plan-scale 1,0.1,0.02 2>&1 | tail -1
  done
  echo "===== $ARM ====="
  PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/audit_compare.py \
    --ours-root "$OUT/$ARM" --ours-name pred.osu --base-root "$HOME/vc4k_test/v3" --songs "$SONGS" 2>&1
  echo "===== gain $ARM ====="
  PYTHONPATH="$HOME/vc4k/repo/src" ~/vc4k/.venv/bin/python scripts/hpc/plan_gain_probe.py \
    --ours-root "$OUT/$ARM" --songs 1677199_4399292,434405_937378,2170099_4579796 2>&1
done
echo "================ done ================"

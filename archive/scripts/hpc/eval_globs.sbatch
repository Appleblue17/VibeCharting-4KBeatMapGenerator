#!/bin/bash
# Acceptance over baselines plus every ctrl*sub_s*.pt / ctrl*full.pt / dbg_ctrl.pt present.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_evalglobs
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/evalglobs_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/evalglobs_%j.err
#SBATCH -n 8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
ARGS="formal4_15k=data/vc4k/out/formal4_15000.pt formal4_21k=data/vc4k/out/formal4.pt"
for p in data/vc4k/out/ctrl*sub_s*.pt data/vc4k/out/ctrl*full.pt data/vc4k/out/dbg_ctrl.pt; do
  [ -f "$p" ] || continue
  n=$(basename "$p" .pt)
  ARGS="$ARGS $n=$p"
done
echo "models:$ARGS"
python scripts/audio_alignment_report.py $ARGS \
  --charts 30 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 \
  --device cuda --swap
echo "================ done ================"

#!/bin/bash
# Acceptance over whichever of 15k/21k/ctrl600/ctrl21full/ctrl15full exist.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_cevalall
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/cevalall_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/cevalall_%j.err
#SBATCH -n 8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
ARGS=""
for spec in formal4_15k=data/vc4k/out/formal4_15000.pt formal4_21k=data/vc4k/out/formal4.pt ctrl600=data/vc4k/out/dbg_ctrl.pt ctrl21full=data/vc4k/out/ctrl21full.pt ctrl15full=data/vc4k/out/ctrl15full.pt; do
  p=${spec#*=}
  if [ -f "$p" ]; then ARGS="$ARGS $spec"; fi
done
echo "models:$ARGS"
python scripts/audio_alignment_report.py $ARGS \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 \
  --device cuda --swap
echo "================ done ================"

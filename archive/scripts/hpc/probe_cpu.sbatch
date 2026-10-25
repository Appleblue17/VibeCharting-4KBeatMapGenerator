#!/bin/bash
# Quick CPU-only calibration probe on the idle debug partition: over-dispersion of the state
# softmax for formal4_15k vs formal4_21k, no training, no GPU. 30-min cap.
#SBATCH -p debug
#SBATCH -J vc4k_probe
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/probe_cpu_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/probe_cpu_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"
echo "================ 15k ================"
python scripts/probe_state_calibration.py data/vc4k/out/formal4_15000.pt \
  --charts 6 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount
echo "================ 21k ================"
python scripts/probe_state_calibration.py data/vc4k/out/formal4.pt \
  --charts 6 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount
echo "================ done ================"

#!/bin/bash
# Where exactly does the model collapse? top-1 coarse vs fine positions, per-row note counts,
# and whether the difficulty input actually shifts output density.
#SBATCH -p debug
#SBATCH -J vc4k_probe
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/probe_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/probe_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
run () {
  echo "################ $1 (limit $2) ################"
  python scripts/diagnose_stage1.py --out "$1" \
    --data data/vc4k/samples --cache data/vc4k/mel --limit "$2" --seed 0 \
    --examples 4 --split val --max-enc-tokens 8192 --stem-strides 1,2,2,2 --device cuda \
    --difficulty-sweep 1,3,5,7
}
run data/vc4k/out/abl2_none.pt 400
run data/vc4k/out/first.pt 5000

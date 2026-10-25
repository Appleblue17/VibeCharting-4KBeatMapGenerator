#!/bin/bash
# v4a.5 round 1: generate 20 self-prefix token streams from the current model.
#SBATCH -p debug
#SBATCH -J vc4k_genpre
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gen_prefix_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gen_prefix_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/self_prefix"
rm -rf "$OUT"; mkdir -p "$OUT"
python scripts/hpc/gen_prefix.py --ckpt data/vc4k/out/v4a4_planlevel_gc.pt --count 20 --out-dir "$OUT" --device cuda
echo "================ done ================"

#!/bin/bash
# 8-step smoke test of the rebalanced sampler; checks cut categories and checkpoint saving.
#SBATCH -p debug
#SBATCH -J vc4k_smoke
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/smoke_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/smoke_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
set -euo pipefail
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTHONPATH="$PWD/src"

rm -rf "$HOME/vc4k_test/smoke_prefix"
mkdir -p "$HOME/vc4k_test/smoke_prefix"
for s in 724338_3261960 1128610_3526592 347890_769866 2106008_4419089; do
  cp "$HOME/vc4k_test/census_hard/$s.npz" "$HOME/vc4k_test/smoke_prefix/$s.npz"
done

python scripts/hpc/train_self_prefix.py \
  --ckpt data/vc4k/out/v4a15_embed_formal_rep.pt \
  --prefix-dir "$HOME/vc4k_test/smoke_prefix" \
  --out data/vc4k/out/v4a_smoke_rebalance.pt \
  --teacher-data data/vc4k/samples --teacher-limit 8 \
  --steps 8 --accum 2 --self-prob 0.75 --self-cuts 4 \
  --plan-free --repeat-weight 1.0 --repeat-song-prob 0.75 --repeat-loop-prob 0.9 \
  --repeat-cut-weights 0.30,0.45,0.20,0.05 --repeat-min-identical 8 \
  --save-every 4 --seed 7 --device cuda
echo "===== smoke done ====="

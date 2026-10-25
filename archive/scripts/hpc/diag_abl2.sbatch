#!/bin/bash
# Generation-length / EOS diagnostic for the round-2 ablation checkpoints.
#SBATCH -p debug
#SBATCH -J vc4k_diag4
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/diag4_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/diag4_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
for ckpt in abl2_none abl2_state abl2_both; do
  echo "################ ${ckpt} ################"
  python scripts/diagnose_stage1.py --out "data/vc4k/out/${ckpt}.pt" \
    --data data/vc4k/samples --cache data/vc4k/mel --limit 400 --seed 0 \
    --examples 6 --split val --max-enc-tokens 8192 --stem-strides 1,2,2,2 --device cuda 2>&1 | \
    grep -E "checkpoint|generation length|head tokens|BAR tokens|songs ending|state head|recall|oracle|free-running|mean per-example|micro-F1|^  [0-9]+th|quarter|triplet"
done

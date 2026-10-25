#!/bin/bash
# Fixed-length (EOS-forbidden-until-n_bars) vs EOS-allowed greedy decode, on the round-2 checkpoints.
#SBATCH -p debug
#SBATCH -J vc4k_fixed
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/fixed_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/fixed_%j.err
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
    --examples 4 --split val --max-enc-tokens 8192 --stem-strides 1,2,2,2 --device cuda
done

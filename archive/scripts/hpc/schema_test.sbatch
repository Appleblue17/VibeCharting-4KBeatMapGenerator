#!/bin/bash
# Debug-queue test of the EOS-less fixed-length schema: short train, then diagnose.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/schema_test.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_schema
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/schema_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/schema_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/train_stage1.py --data data/vc4k/samples --cache data/vc4k/mel \
  --out data/vc4k/out/schema_fixed.pt --limit 400 --seed 0 --steps 1200 \
  --d-model 160 --layers 3 --band 16 --enc-band 64 --conv-stride 8 --stem-strides 1,2,2,2 \
  --device cuda --amp --accum 4 --max-enc-tokens 8192 --dropout 0.1 --lr 3e-4 \
  --log-every 100 --save-every 400 --val-every 400 --val-loss-examples 4 \
  --eval-examples 8
echo "================ diagnostic ================"
python scripts/diagnose_stage1.py --out data/vc4k/out/schema_fixed.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --limit 400 --seed 0 \
  --examples 3 --split val --max-enc-tokens 8192 --stem-strides 1,2,2,2 --device cuda \
  --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7

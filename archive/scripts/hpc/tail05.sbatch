#!/bin/bash
# Soft-tail arm: tail_weight 0.5, 600 steps from 15k, then generate 1412241 (the song whose hold
# count dropped 560 -> 9) to check whether a lower weight preserves holds while fixing giants.
#SBATCH -p debug
#SBATCH -J vc4k_t05
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail05_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail05_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python scripts/train_stage1.py --config configs/dbg_tail15.toml --device cuda \
  --tail-weight 0.5 --steps 600 --limit 4000 --out data/vc4k/out/dbg_tail05.pt \
  --log-every 50 --save-every 300 --val-every 0
OSU=$(ls data/vc4k/samples/1412241_2911240/*.osu | head -1)
python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_tail05.pt \
  --out "data/vc4k/out/tail05_1412241_2911240_T1.0.osu" --difficulty 4.94338 \
  --temperature 1.0 --seed 0 --device cuda
python scripts/pattern_report.py --chart data/vc4k/out/tail05_1412241_2911240_T1.0.osu
echo "================ done ================"

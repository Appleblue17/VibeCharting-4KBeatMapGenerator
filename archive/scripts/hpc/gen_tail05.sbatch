#!/bin/bash
# Generate 1412241 (over-tailed by tail600) and BLACK from the tail_weight 0.5 checkpoint.
#SBATCH -p debug
#SBATCH -J vc4k_g05
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gen05_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gen05_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"
OSU=$(ls data/vc4k/samples/1412241_2911240/*.osu | head -1)
python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_tail05.pt \
  --out "data/vc4k/out/tail05_1412241_2911240_T1.0.osu" --difficulty 4.94338 \
  --temperature 1.0 --seed 0 --device cuda
OSU=$(ls data/vc4k/samples/200552_475385/*.osu | head -1)
python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_tail05.pt \
  --out "data/vc4k/out/tail05_200552_475385_T1.0.osu" --difficulty 2.1129 \
  --temperature 1.0 --seed 0 --device cuda
python scripts/pattern_report.py --chart data/vc4k/out/tail05_1412241_2911240_T1.0.osu data/vc4k/out/tail05_200552_475385_T1.0.osu
echo "================ done ================"

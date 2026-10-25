#!/bin/bash
# Generate BLACK or WHITE? from the saved 600-step tail model and score it.
#SBATCH -p debug
#SBATCH -J vc4k_tgen
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_gen_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_gen_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OSU=$(ls data/vc4k/samples/200552_475385/*.osu | head -1)
for T in 1.0 0.5; do
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_tail_dbg.pt \
    --out "data/vc4k/out/tail600_200552_475385_T${T}.osu" --difficulty 2.1129 \
    --temperature "$T" --seed 0 --device cuda
done
python scripts/pattern_report.py --chart data/vc4k/out/tail600_200552_475385_*.osu
echo "================ done ================"

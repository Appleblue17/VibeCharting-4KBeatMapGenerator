#!/bin/bash
# Control: generate 1412241 from the jack600 and tail1200 checkpoints to see whether the
# half-length truncation is caused by the tail loss or by the short fine-tune in general.
#SBATCH -p debug
#SBATCH -J vc4k_trunc
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/trunc_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/trunc_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"
OSU=$(ls data/vc4k/samples/1412241_2911240/*.osu | head -1)
for M in dbg_jack_dbg dbg_tail1200 dbg_tail05; do
  python scripts/generate.py --osu "$OSU" --ckpt "data/vc4k/out/$M.pt" \
    --out "data/vc4k/out/trunc_${M}_1412241_T1.0.osu" --difficulty 4.94338 \
    --temperature 1.0 --seed 0 --device cuda
done
python scripts/pattern_report.py --chart data/vc4k/out/trunc_*_1412241_T1.0.osu
echo "================ done ================"

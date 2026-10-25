#!/bin/bash
# Quick debug test of one loss arm, selected by $1 (tail|jack), 600 steps, limit 4000, then
# generate BLACK or WHITE? at T=1.0 and report pattern metrics. 30-minute partition cap.
#SBATCH -p debug
#SBATCH -J vc4k_arm
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_arm_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_arm_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
ARM="${1:-tail}"
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname) arm=$ARM"; nvidia-smi -L
echo "================ fine-tune $ARM (600 steps, limit 4000) ================"
python scripts/train_stage1.py --config "configs/dbg_${ARM}15.toml" --device cuda \
  --steps 600 --limit 4000 --out "data/vc4k/out/dbg_${ARM}_dbg.pt" \
  --log-every 50 --save-every 600 --val-every 0
echo "================ generate BLACK or WHITE? ================"
OSU=$(ls data/vc4k/samples/200552_475385/*.osu | head -1)
python scripts/generate.py --osu "$OSU" --ckpt "data/vc4k/out/dbg_${ARM}_dbg.pt" \
  --out "data/vc4k/out/${ARM}_dbg_200552_475385_T1.0.osu" --difficulty 2.1129 \
  --temperature 1.0 --seed 0 --device cuda
python scripts/pattern_report.py --chart "data/vc4k/out/${ARM}_dbg_200552_475385_T1.0.osu"
echo "================ done $ARM ================"

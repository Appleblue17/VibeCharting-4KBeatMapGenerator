#!/bin/bash
# Continue the 600-step tail model to 1200 steps (resume loads the --out checkpoint), then generate
# BLACK or WHITE? and score it. Debug partition, 30-minute cap.
#SBATCH -p debug
#SBATCH -J vc4k_tcont
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_cont_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_cont_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
cp -n data/vc4k/out/dbg_tail_dbg.pt data/vc4k/out/dbg_tail1200.pt
echo "================ resume tail 600 -> 1200 ================"
python scripts/train_stage1.py --config configs/dbg_tail15.toml --device cuda \
  --resume --out data/vc4k/out/dbg_tail1200.pt --steps 1200 --limit 4000 \
  --log-every 50 --save-every 300 --val-every 0
echo "================ generate BLACK or WHITE? ================"
OSU=$(ls data/vc4k/samples/200552_475385/*.osu | head -1)
python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_tail1200.pt \
  --out "data/vc4k/out/tail1200_200552_475385_T1.0.osu" --difficulty 2.1129 \
  --temperature 1.0 --seed 0 --device cuda
python scripts/pattern_report.py --chart data/vc4k/out/tail1200_200552_475385_T1.0.osu
echo "================ done ================"

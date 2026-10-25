#!/bin/bash
# Quick debug-partition test of the hold-tail loss: 300 steps from 15k, then generate the
# pathological BLACK or WHITE? song and report its hold lengths. 30-minute partition cap.
#SBATCH -p debug
#SBATCH -J vc4k_taildbg
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_dbg_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_dbg_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ tail fine-tune (300 steps, limit 2000) ================"
python scripts/train_stage1.py --config configs/dbg_tail15.toml --device cuda \
  --steps 300 --limit 2000 --out data/vc4k/out/dbg_tail_dbg.pt \
  --log-every 50 --save-every 300 --val-every 0
echo "================ generate BLACK or WHITE? ================"
OSU=$(ls data/vc4k/samples/200552_475385/*.osu | head -1)
python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_tail_dbg.pt \
  --out data/vc4k/out/tail_dbg_200552_T1.0.osu --difficulty 2.1129 --temperature 1.0 --seed 0 \
  --device cuda
python scripts/pattern_report.py --chart data/vc4k/out/tail_dbg_200552_T1.0.osu
echo "================ done ================"

#!/bin/bash
# Attention/context audit + difficulty->style sweep for the complaints from the v2 playtest.
#SBATCH -p debug
#SBATCH -J vc4k_style
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/style_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/style_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "=========== probe dbg_ctrl teacher-forced ==========="
python scripts/probe_attention.py data/vc4k/out/dbg_ctrl.pt
echo "=========== probe dbg_ctrl generated T=1.0 ==========="
python scripts/probe_attention.py data/vc4k/out/dbg_ctrl.pt --generate --temperature 1.0
echo "=========== probe formal4 21k generated T=1.0 ==========="
python scripts/probe_attention.py data/vc4k/out/formal4.pt --generate --temperature 1.0
echo "=========== context ablation dbg_ctrl ==========="
python scripts/probe_context.py data/vc4k/out/dbg_ctrl.pt
echo "=========== context ablation formal4 ==========="
python scripts/probe_context.py data/vc4k/out/formal4.pt
echo "=========== difficulty target sweep ==========="
OSU=$(ls data/vc4k/samples/1412241_2911240/*.osu | head -1)
for D in 1.0 3.0 5.0 7.0; do
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_ctrl.pt \
    --out "data/vc4k/out/style_sweep_d$D.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda
done
python scripts/style_report.py --chart data/vc4k/out/style_sweep_d*.osu
echo "=========== done ==========="

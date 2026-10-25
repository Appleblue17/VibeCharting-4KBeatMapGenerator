#!/bin/bash
# Predictive-sharpness / calibration probe. Question: is formal5's over-used pair alternation an
# over-confidence (over-fitting / over-sharpening) effect, or do the clean 500-step warm-started
# checkpoints share the same predictive sharpness?
#
# Part 1 (true prefix): joint state entropy Hjoint, mean max-prob, teacher-forced cross-entropy CE,
#   and a temperature-scaling scan T* on held-out charts. T* > 1 means the softmax is over-confident.
#   Hjoint/CE are read off the full 5^4 joint, so the independent (formal4) and joint (formal5, v2)
#   heads are comparable.
# Part 2 (own prefix): the same sharpness numbers teacher-forced on each model's OWN generated chart,
#   to see whether the model is already over-confident on the context it produced.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/sharpness_probe.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_sharp
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/sharp_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/sharp_%j.err
#SBATCH -n 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

echo "=========== true-prefix predictive sharpness ==========="
python scripts/probe_state_bias.py \
  formal5=data/vc4k/out/formal5.pt \
  formal4=data/vc4k/out/formal4.pt \
  formal4_15000=data/vc4k/out/formal4_15000.pt \
  dbg_joint15=data/vc4k/out/dbg_joint15.pt \
  timing_v2ctrl=data/vc4k/out/timing_v2ctrl.pt \
  timing_v2_32=data/vc4k/out/timing_v2_32.pt \
  dbg_v2=data/vc4k/out/dbg_v2.pt \
  --charts 8 --limit 10000 --top-n 10000 --rank-by playcount --seed 0 \
  --device cuda --temperatures 0.5,0.7,1.0,1.3,1.6,2.0

echo "=========== own-prefix predictive sharpness (free-running context) ==========="
python scripts/probe_generated_prefix.py formal5=data/vc4k/out/formal5.pt \
  --song 1412241_2911240 --chart "$HOME/vc4k_test/osz_cmp45/formal5-1412241_2911240-*.osu" \
  --device cuda --temperatures 0.7,1.0,1.6
python scripts/probe_generated_prefix.py formal4=data/vc4k/out/formal4.pt \
  --song 1412241_2911240 --chart "$HOME/vc4k_test/osz_cmp45/formal4-1412241_2911240-*.osu" \
  --device cuda --temperatures 0.7,1.0,1.6
python scripts/probe_generated_prefix.py timing_v2ctrl=data/vc4k/out/timing_v2ctrl.pt \
  --song 1412241_2911240 --chart "$HOME/vc4k_test/osz_band/timing_v2ctrl-1412241_2911240-*.osu" \
  --device cuda --temperatures 0.7,1.0,1.6
echo "================ done ================"

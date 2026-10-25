#!/bin/bash
# Debug-queue test #2: the factored head (unweighted BAR-vs-POS structural head + a position
# head weighted by subdivision) on top of the objective and audio-span window from test #1.
# vs job 12966289, which used the single 769-way head weighted per raw position.
#   - weighted CE (head + state, sqrt)          ISSUE-RECORD ISS-08
#   - auxiliary per-bar density loss            ISSUE-RECORD ISS-15
#   - difficulty dropout + encoder-only bias    ISSUE-RECORD ISS-15
#   - training window runs to the end of audio  ISSUE-RECORD ISS-10
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/obj_test.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_obj
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/obj_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/obj_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ train ================"
python scripts/train_stage1.py --config configs/debug.toml \
  --device cuda --out data/vc4k/out/obj_debug2.pt
echo "================ diagnostic ================"
python scripts/diagnose_stage1.py --out data/vc4k/out/obj_debug2.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --cached-only --limit 400 --seed 0 \
  --examples 3 --split val --max-enc-tokens 8192 --stem-strides 1,2,2,2 --device cuda \
  --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7
echo "================ legality + density check ================"
OSU=$(ls data/vc4k/samples/1005234_2103859/*.osu 2>/dev/null | head -1)
if [ -n "$OSU" ]; then
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/obj_debug2.pt \
    --out /tmp/obj_check.osu --difficulty 4.77757 --temperature 1.0 --seed 0 \
    --device cpu --logit-adjust || echo "generate step failed (non-fatal)"
else
  echo "sample 1005234_2103859 not present; skipping generate check"
fi

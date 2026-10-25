#!/bin/bash
# v4a arm evaluation: generate three songs from each debug arm and compare stars/texture against
# the human chart and v3. Runs after the debug array (dependency), so all five checkpoints exist.
# Submit: scripts/hpc/ssh.sh 'sbatch --dependency=afterany:13250207 ~/vc4k/repo/scripts/hpc/v4a_probe_eval.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_v4aeval
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4aeval_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4aeval_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/v4a_arms"
rm -rf "$OUT"; mkdir -p "$OUT"

for arm in l05 dbg l20 w04 w16; do
  CKPT="data/vc4k/out/v4a_plan_$arm.pt"
  [ -f "$CKPT" ] || { echo "missing $CKPT"; continue; }
  for spec in "1347618_2790753:5.66" "2347454_5109529:2.50" "1677199_4399292:5.62"; do
    F=${spec%%:*}; D=${spec##*:}
    mkdir -p "$OUT/$arm/$F"
    OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
    echo "== $arm $F d=$D =="
    python scripts/generate.py --osu "$OSU" --ckpt "$CKPT" \
      --out "$OUT/$arm/$F/v4a.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
      --device cuda --max-hold-beats 32 --version "v4a $arm" 2>&1 | tail -1
  done
done

echo "================ metrics ================"
for arm in l05 dbg l20 w04 w16; do
  [ -d "$OUT/$arm" ] || continue
  echo "---- arm $arm ----"
  PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python \
    scripts/hpc/audit_compare.py --ours-root "$OUT/$arm" --ours-name v4a.osu \
    --base-root "$HOME/vc4k_test/v3" --base-name v3.osu 2>&1 | tail -25
done
echo "================ done ================"

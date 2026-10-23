#!/bin/bash
# v4a snapshot probe: is the final checkpoint past the sweet spot? Generates four songs (the two
# regressions 1677199/1072867, plus 1347618 and 2347454) from every 500-step snapshot and reports
# stars/texture against v3, plus the profile probe for each snapshot.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/v4a_snapshot_probe.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_v4asnap
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a_snap_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a_snap_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/v4a_snap"
rm -rf "$OUT"; mkdir -p "$OUT"
SONGS="1677199_4399292 1072867_2245375 1347618_2790753 2347454_5109529"

for CK in step000500 step001000 step001500 step002000 step002500 final; do
  if [ "$CK" = "final" ]; then P=data/vc4k/out/v4a_plan.pt; else P=data/vc4k/out/v4a_plan_$CK.pt; fi
  [ -f "$P" ] || { echo "missing $P"; continue; }
  echo "================ $CK ================"
  for spec in "1677199_4399292:5.62" "1072867_2245375:4.46" "1347618_2790753:5.66" "2347454_5109529:2.50"; do
    F=${spec%%:*}; D=${spec##*:}
    mkdir -p "$OUT/$CK/$F"
    OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
    python scripts/generate.py --osu "$OSU" --ckpt "$P" \
      --out "$OUT/$CK/$F/v4a.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
      --device cuda --max-hold-beats 32 --version "v4a $CK" 2>&1 | tail -1
  done
  PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python \
    scripts/hpc/audit_compare.py --ours-root "$OUT/$CK" --base-root "$HOME/vc4k_test/v3" \
    --songs "$SONGS" 2>&1 | grep -E "^(base|ours) |song|1677199|1072867|1347618|2347454"
  python scripts/hpc/profile_probe.py --ckpt "$P" --count 10 --device cuda 2>&1 | tail -5
done
echo "================ done ================"

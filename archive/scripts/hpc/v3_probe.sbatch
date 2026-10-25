#!/bin/bash
# v3 probe: is the one-hand lock a difficulty-calibration artefact or a late-training state
# collapse? Five songs, each at {final@target, final@target-1, final@target-1.5,
# step5000@target, step8000@target}, then the same hand/density metrics as the 30-song audit.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/v3_probe.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_v3probe
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v3probe_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v3probe_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/v3_probe"
rm -rf "$OUT"; mkdir -p "$OUT"

# The worst offenders from the 30-song audit: two high-d star blow-ups, one long right-hand run,
# Shoujo A, and one low-d song that still locked.
for spec in "1347618_2790753:5.66" "1677199_4399292:5.62" "2019520_5130443:7.42" \
            "829383_1921554:2.62" "2347454_5109529:2.50"; do
  F=${spec%%:*}; D=${spec##*:}
  mkdir -p "$OUT/$F"
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  cp "$HOME/vc4k_test/v3/$F/v3.osu" "$OUT/$F/target.osu"
  for pair in "cal10:1.0" "cal15:1.5"; do
    TAG=${pair%%:*}; OFF=${pair##*:}
    DD=$(python -c "print(round(max(1.0, $D - $OFF), 2))")
    echo "== $F $TAG d=$DD =="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v3.pt \
      --out "$OUT/$F/$TAG.osu" --difficulty "$DD" --temperature 1.0 --seed 0 --device cuda \
      --max-hold-beats 32 --version "v3 $TAG" 2>&1 | tail -1
  done
  for S in 005000 008000; do
    echo "== $F step$S d=$D =="
    python scripts/generate.py --osu "$OSU" --ckpt "data/vc4k/out/v3_step$S.pt" \
      --out "$OUT/$F/step$S.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda \
      --max-hold-beats 32 --version "v3 step$S" 2>&1 | tail -1
  done
done

echo "================ metrics ================"
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/v3_probe.py "$OUT"
echo "================ done ================"

#!/bin/bash
# Quick arm-A diagnosis while the main fine-tune job trains arm B: 5 probe songs from the
# 750/1500 checkpoints at target d and d-1, seed 0 for both and seed 1 for the final checkpoint.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/ft_a_eval.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_fta
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/fta_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/fta_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/ft_a"
rm -rf "$OUT"; mkdir -p "$OUT"

for spec in "1347618_2790753:5.66" "1677199_4399292:5.62" "2019520_5130443:7.42" \
            "829383_1921554:2.62" "2347454_5109529:2.50"; do
  F=${spec%%:*}; D=${spec##*:}
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D1=$(python -c "print(round(max(1.0, $D - 1.0), 2))")

  # 750-step checkpoint: target d, seed 0 only
  mkdir -p "$OUT/A/step000750/d0/s0"
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/ft_v3_step000750.pt \
    --out "$OUT/A/step000750/d0/s0/$F.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
    --device cuda --max-hold-beats 32 --version "ftA 750 d0" 2>&1 | tail -1

  # 1500-step checkpoint: both difficulties, two seeds
  for dt in "d0:$D" "d1:$D1"; do
    DTAG=${dt%%:*}; DD=${dt##*:}
    for SEED in 0 1; do
      mkdir -p "$OUT/A/step001500/$DTAG/s$SEED"
      python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/ft_v3_step001500.pt \
        --out "$OUT/A/step001500/$DTAG/s$SEED/$F.osu" --difficulty "$DD" \
        --temperature 1.0 --seed "$SEED" --device cuda --max-hold-beats 32 \
        --version "ftA 1500 $DTAG s$SEED" 2>&1 | tail -1
    done
  done
done

echo "================ metrics ================"
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/v3_ft_probe.py "$OUT"
echo "================ done ================"

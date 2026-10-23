#!/bin/bash
# v3 fine-tune probe. Arm A: ft_f5 recipe from the 10k checkpoint on the same reweight 0.3 data.
# Arm B: same but reweight 1.0, to isolate whether the flattened data mix maintains the one-hand
# mode. Then 5 songs x 2 checkpoints x 2 difficulties x 2 seeds per arm, and the hand metrics.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/v3_ft.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_ftv3
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ftv3_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ftv3_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

echo "================ fine-tune arm A (same data) ================"
python scripts/train_stage1.py --config configs/ft_v3.toml --device cuda
echo "================ fine-tune arm B (reweight 1.0) ================"
python scripts/train_stage1.py --config configs/ft_v3_rw10.toml --device cuda
echo "=== checkpoints ==="; ls -la data/vc4k/out/ft_v3*.pt

OUT="$HOME/vc4k_test/v3_ft"
rm -rf "$OUT"; mkdir -p "$OUT"

for spec in "1347618_2790753:5.66" "1677199_4399292:5.62" "2019520_5130443:7.42" \
            "829383_1921554:2.62" "2347454_5109529:2.50"; do
  F=${spec%%:*}; D=${spec##*:}
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D1=$(python -c "print(round(max(1.0, $D - 1.0), 2))")
  for pair in "A:ft_v3" "B:ft_v3_rw10"; do
    ARM=${pair%%:*}; BASE=${pair##*:}
    for CK in step000750 step001500; do
      CKPT="data/vc4k/out/${BASE}_${CK}.pt"
      for dt in "d0:$D" "d1:$D1"; do
        DTAG=${dt%%:*}; DD=${dt##*:}
        for SEED in 0 1; do
          mkdir -p "$OUT/$ARM/$CK/$DTAG/s$SEED"
          python scripts/generate.py --osu "$OSU" --ckpt "$CKPT" \
            --out "$OUT/$ARM/$CK/$DTAG/s$SEED/$F.osu" --difficulty "$DD" \
            --temperature 1.0 --seed "$SEED" --device cuda --max-hold-beats 32 \
            --version "ftv3 $ARM $CK $DTAG s$SEED" 2>&1 | tail -1
        done
      done
    done
  done
done

echo "================ metrics ================"
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/v3_ft_probe.py "$OUT"
echo "================ done ================"

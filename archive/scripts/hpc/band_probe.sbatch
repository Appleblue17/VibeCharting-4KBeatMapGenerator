#!/bin/bash
# Band-width probe: paired 500-step checkpoints from the same init, differing only in the
# cross-attention window (timing_v2_16 banded +/-16, timing_v2_32 banded +/-32, timing_v2ctrl dense).
# Generate the same four songs and compare the pair-alternation usage against human / formal5.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/band_probe.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_band
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/band_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/band_%j.err
#SBATCH -n 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_band"
mkdir -p "$OUT"
echo "=========== generate with each window ==========="
for M in timing_v2_16 timing_v2_32 timing_v2ctrl; do
  for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385; do
    OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
    D=$(python -c "import json;print(json.load(open('data/vc4k/samples/$F/meta.json'))['difficultyrating'])" 2>/dev/null || echo 5.0)
    for T in 1.0 0.7; do
      NAME="$M-$F-d$D-T$T"
      echo "=== $NAME ==="
      python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/$M.pt \
        --out "$OUT/$NAME.osu" --difficulty "$D" --temperature "$T" --seed 0 \
        --device cuda --osz-dir "$OUT"
      mv "$OUT/$F.osz" "$OUT/$NAME.osz"
    done
  done
done
echo "=========== pooled run metrics ==========="
python scripts/run_metrics.py \
  human='data/vc4k/samples/*/*.osu' \
  "v2_16_T1=$OUT/timing_v2_16-*-T1.0.osu" \
  "v2_32_T1=$OUT/timing_v2_32-*-T1.0.osu" \
  "ctrl_T1=$OUT/timing_v2ctrl-*-T1.0.osu" \
  "v2_16_T07=$OUT/timing_v2_16-*-T0.7.osu" \
  "v2_32_T07=$OUT/timing_v2_32-*-T0.7.osu" \
  "ctrl_T07=$OUT/timing_v2ctrl-*-T0.7.osu" \
  "formal5_T1=$HOME/vc4k_test/osz_cmp45/formal5-*-T1.0.osu" \
  "formal4_T1=$HOME/vc4k_test/osz_cmp45/formal4-*-T1.0.osu"
echo "=== produced ==="; ls "$OUT" | wc -l
echo "================ done ================"

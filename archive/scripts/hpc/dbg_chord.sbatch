#!/bin/bash
# Chord-count moment-loss arm: probe calibration of 15k vs 21k, fine-tune 21k with the chord
# loss, then probe + acceptance + generate so it can be compared with formal4 (21k).
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_chord
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_chord_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_chord_%j.err
#SBATCH -n 8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ calibration: 15k ================"
python scripts/probe_state_calibration.py data/vc4k/out/formal4_15000.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --generate
echo "================ calibration: 21k ================"
python scripts/probe_state_calibration.py data/vc4k/out/formal4.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --generate
echo "================ chord fine-tune (from 21k) ================"
python scripts/train_stage1.py --config configs/dbg_chord.toml --device cuda
echo "================ calibration: chord ================"
python scripts/probe_state_calibration.py data/vc4k/out/dbg_chord.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --generate
echo "================ acceptance: 21k vs chord ================"
python scripts/audio_alignment_report.py formal4_21k=data/vc4k/out/formal4.pt dbg_chord=data/vc4k/out/dbg_chord.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 \
  --device cuda --swap
echo "================ generate review ================"
OUT="$HOME/vc4k_test/osz_dbg_chord"; mkdir -p "$OUT"
for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385 1941403_4084392; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json;print(json.load(open('data/vc4k/samples/$F/meta.json'))['difficultyrating'])" 2>/dev/null || echo 5.0)
  for T in 1.0 0.5; do
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_chord.pt \
      --out "data/vc4k/out/chord_${F}_T${T}.osu" --difficulty "$D" --temperature "$T" --seed 0 \
      --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/chord_${F}_d${D}_T${T}.osz"
  done
done
python scripts/pattern_report.py --chart data/vc4k/out/chord_*.osu
echo "================ done ================"

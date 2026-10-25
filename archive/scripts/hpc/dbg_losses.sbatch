#!/bin/bash
# Full 10k-data tail arm at the validated dose (600 steps); generation path fixed to the actual
# checkpoint. The 2000-step full run matched 15k; the 600-step/4k-subset run beat it (corr +0.59).
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_t600full
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail600full_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail600full_%j.err
#SBATCH -n 8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ tail 600 steps, full data ================"
python scripts/train_stage1.py --config configs/dbg_tail15.toml --device cuda \
  --steps 600 --out data/vc4k/out/dbg_tail600full.pt --save-every 300
echo "================ calibration: tail600full ================"
python scripts/probe_state_calibration.py data/vc4k/out/dbg_tail600full.pt \
  --charts 6 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --generate
echo "================ acceptance: 15k vs tail600full ================"
python scripts/audio_alignment_report.py \
  formal4_15k=data/vc4k/out/formal4_15000.pt \
  tail600full=data/vc4k/out/dbg_tail600full.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 \
  --device cuda --swap
echo "================ generate tail600full ================"
OUT="$HOME/vc4k_test/osz_tail600full"; mkdir -p "$OUT"
for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385 1941403_4084392; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json,sys;print(json.load(open('data/vc4k/samples/'+sys.argv[1]+'/meta.json'))['difficultyrating'])" $F 2>/dev/null || echo 5.0)
  for T in 1.0 0.5; do
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_tail600full.pt \
      --out "data/vc4k/out/tail600full_${F}_T${T}.osu" --difficulty "$D" --temperature "$T" --seed 0 \
      --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/tail600full_${F}_d${D}_T${T}.osz"
  done
done
python scripts/pattern_report.py --chart data/vc4k/out/tail600full_*.osu
echo "================ done ================"

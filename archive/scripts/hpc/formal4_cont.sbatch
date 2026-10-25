#!/bin/bash
# Resume formal4 for +6000 steps (configs/formal4_cont.toml), then rerun the diagnostics.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_f4cont
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/formal4cont_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/formal4cont_%j.err
#SBATCH -n 8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
cp -n data/vc4k/out/formal4.pt data/vc4k/out/formal4_15000.pt
cp -n data/vc4k/out/formal4.log.jsonl data/vc4k/out/formal4_15000.log.jsonl
echo "================ resume train ================"
python scripts/train_stage1.py --config configs/formal4_cont.toml --device cuda
echo "================ acceptance + swap ================"
python scripts/audio_alignment_report.py formal3=data/vc4k/out/formal3.pt formal4_21k=data/vc4k/out/formal4.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 \
  --device cuda --swap
echo "================ difficulty sweep ================"
python scripts/diagnose_stage1.py --out data/vc4k/out/formal4.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --cached-only --top-n 10000 --rank-by playcount \
  --limit 10000 --seed 0 --examples 4 --split val --max-enc-tokens 12288 --stem-strides 1,2,2,2 \
  --device cuda --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7
echo "================ generate review + Digibuprofen ================"
OUT="$HOME/vc4k_test/osz_formal4_21k"; mkdir -p "$OUT"
for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385 1941403_4084392; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json;print(json.load(open('data/vc4k/samples/$F/meta.json'))['difficultyrating'])" 2>/dev/null || echo 5.0)
  for T in 1.0 0.5; do
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/formal4.pt \
      --out "data/vc4k/out/f4cont_${F}_T${T}.osu" --difficulty "$D" --temperature "$T" --seed 0 \
      --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/f4cont_${F}_d${D}_T${T}.osz"
  done
done
python scripts/pattern_report.py --chart data/vc4k/out/f4cont_*.osu

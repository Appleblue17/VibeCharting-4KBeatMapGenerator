#!/bin/bash
# Head-to-head: formal4 (v1, 21k steps, summaries + supervised align) vs formal5 (v2, 15k steps,
# banded cross-attention, joint head, no summaries/align). Identical held-out diagnostic, energy
# alignment report, and generated charts for both models on the same songs/temperatures.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/compare45.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_cmp45
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/cmp45_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/cmp45_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
COMMON="--data data/vc4k/samples --cache data/vc4k/mel --cached-only --top-n 10000 --rank-by playcount --limit 10000 --seed 0 --max-enc-tokens 16000 --stem-strides 1,2,2,2 --device cuda"
echo "=========== diagnose formal4 (v1) ==========="
python scripts/diagnose_stage1.py --out data/vc4k/out/formal4.pt $COMMON --examples 8 --split val --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7
echo "=========== diagnose formal5 (v2) ==========="
python scripts/diagnose_stage1.py --out data/vc4k/out/formal5.pt $COMMON --examples 8 --split val --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7
echo "=========== energy alignment formal4 vs formal5 ==========="
python scripts/audio_alignment_report.py formal4=data/vc4k/out/formal4.pt formal5=data/vc4k/out/formal5.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount --temperature 1.0 --device cuda --swap
echo "=========== generate formal4 vs formal5 ==========="
OUT="$HOME/vc4k_test/osz_cmp45"
PLAIN="$OUT/plain"
mkdir -p "$OUT" "$PLAIN"
for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json;print(json.load(open('data/vc4k/samples/$F/meta.json'))['difficultyrating'])" 2>/dev/null || echo 5.0)
  for T in 1.0 0.7; do
    for M in formal4 formal5; do
      NAME="$M-$F-d$D-T$T"
      echo "=== $NAME ==="
      python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/$M.pt \
        --out "$OUT/$NAME.osu" --difficulty "$D" --temperature "$T" --seed 0 \
        --device cuda --osz-dir "$OUT"
      mv "$OUT/$F.osz" "$OUT/$NAME.osz"
      cp "$OUT/$NAME.osu" "$PLAIN/"
    done
  done
done
echo "=========== style metrics: human corpus, then generated charts ==========="
python scripts/style_report.py --corpus --samples-per-bin 40
python scripts/style_report.py --chart "$PLAIN"/*.osu
echo "=== produced ==="; ls -la "$OUT"
echo "================ done ================"

#!/bin/bash
# v3 formal run: RoPE + 6+6 layers + cross_band 128, warm-started from ft1500, full 16,400-chart
# corpus with a flattened difficulty reweight. Design and gates: docs/PLAN-V3.md.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/v3.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_v3
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v3_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v3_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

echo "================ train ================"
python scripts/train_stage1.py --config configs/v3.toml --device cuda
echo "=== checkpoints ==="; ls -la data/vc4k/out/v3*.pt

echo "================ held-out diagnostic ================"
python scripts/diagnose_stage1.py --out data/vc4k/out/v3.pt \
  --data data/vc4k/samples --cache data/vc4k/mel --cached-only --limit 16400 --seed 0 \
  --top-n 0 --exclude-sets "1072867,1128596,1307846,1347618,1359424,1386965,1429714,1557840,1602476,1638216,1677199,1736080,1921040,1925249,1961221,1984411,2019520,2021201,2163301,2170099,2347454,272785,415886,424743,434405,587439,598277,642016,829383,928232" \
  --examples 12 --split val --max-enc-tokens 16000 --max-tokens 16384 --stem-strides 1,2,2,2 \
  --device cuda --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7

echo "================ difficulty-matched generation (30 held-out songs) ================"
SONGS="1072867_2245375 1128596_2422800 1307846_2711344 1347618_2790753 1359424_3618014 1386965_2864883 1429714_3086631 1557840_3182325 1602476_3272578 1638216_3344055 1677199_4399292 1736080_3548186 1921040_3973406 1925249_4138088 1961221_4064579 1984411_4121559 2019520_5130443 2021201_4209296 2163301_4562249 2170099_4579796 2347454_5109529 272785_640821 415886_901049 424743_952615 434405_937378 587439_1243935 598277_1266266 642016_1361219 829383_1921554 928232_1938851"
OUT="$HOME/vc4k_test/v3"; mkdir -p "$OUT"
for F in $SONGS; do
  mkdir -p "$OUT/$F"
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['difficultyrating'])" "data/vc4k/samples/$F/meta.json")
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v3.pt \
    --out "$OUT/$F/v3.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda \
    --max-hold-beats 32 2>&1 | tail -1
  echo "generated $F d=$D"
done

echo "================ done ================"

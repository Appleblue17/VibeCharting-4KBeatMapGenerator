#!/bin/bash
# ft1500 vs Mapperatorinator V32 on the same 30 held-out charts as docs/COMPARISON.md.
# Our model gets the human reference star rating as --difficulty (the knob tracks the rating on normal
# songs), Mapperatorinator gets difficulty=<same star rating> with the human .osu as timing context.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/mapperator_ft1500.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_mapft
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/mapft_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/mapft_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
module load anaconda3 2>/dev/null || true
for d in /hpc2ssd/softwares/ffmpeg/bin /hpc2ssd/softwares/ffmpeg; do
  if [ -x "$d/ffmpeg" ]; then export PATH="$d:$PATH"; break; fi
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TQDM_DISABLE=1
REPO=$HOME/vc4k/repo
MAP=$HOME/mapperatorinator
OUT=$HOME/vc4k_test/mapperator_ft1500
mkdir -p "$OUT" "$HOME/vc4k_test/logs"
SONGS="1072867_2245375 1128596_2422800 1307846_2711344 1347618_2790753 1359424_3618014 1386965_2864883 1429714_3086631 1557840_3182325 1602476_3272578 1638216_3344055 1677199_4399292 1736080_3548186 1921040_3973406 1925249_4138088 1961221_4064579 1984411_4121559 2019520_5130443 2021201_4209296 2163301_4562249 2170099_4579796 2347454_5109529 272785_640821 415886_901049 424743_952615 434405_937378 587439_1243935 598277_1266266 642016_1361219 829383_1921554 928232_1938851"

cd "$REPO"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

echo "================ ours (ft1500) ================"
for F in $SONGS; do
  mkdir -p "$OUT/$F/ours"
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['difficultyrating'])" "data/vc4k/samples/$F/meta.json")
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/ft_f5_step001500.pt \
    --out "$OUT/$F/ours/ft1500.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda \
    --max-hold-beats 32 2>&1 | tail -1
  echo "ours done $F"
done

echo "================ mapperatorinator ================"
cd "$MAP"
source .venv/bin/activate
python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())"
for F in $SONGS; do
  OSU=$(ls "$REPO/data/vc4k/samples/$F"/*.osu | head -1)
  AUDIO=$(ls "$REPO/data/vc4k/samples/$F"/*.mp3 "$REPO/data/vc4k/samples/$F"/audio.* 2>/dev/null | head -1)
  D=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['difficultyrating'])" "$REPO/data/vc4k/samples/$F/meta.json")
  mkdir -p "$OUT/$F/mapper"
  python inference.py \
    audio_path="'"$AUDIO"'" output_path="'"$OUT/$F/mapper"'" beatmap_path="'"$OSU"'" \
    in_context='[TIMING]' gamemode=3 keycount=4 difficulty="$D" \
    seed=0 export_osz=true >/dev/null 2>&1
  echo "mapper $F exit=$?"
done

echo "================ comparison ================"
cd "$REPO"
source "$HOME/vc4k/.venv/bin/activate"
for F in $SONGS; do
  M=$(ls "$OUT/$F/mapper"/*.osu "$OUT/$F/mapper"/*.osz 2>/dev/null | head -1)
  SPECS="ours=$OUT/$F/ours/ft1500.osu"
  [ -n "$M" ] && SPECS="$SPECS mapperatorinator=$M"
  echo "--- $F ---"
  python scripts/score_chart.py --folder "data/vc4k/samples/$F" --reference $SPECS 2>&1 | grep -vE '^(  ref:|chart )'
done
echo "================ done ================"

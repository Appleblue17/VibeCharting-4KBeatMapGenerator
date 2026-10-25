#!/bin/bash
# Mapperatorinator V32 debug on 3 held-out songs, mania 4K, matched difficulty, plus our best model.
# Our side runs the 15k+4000 fine-tune (dbg_ctrl.pt) AND plain 15k (formal4_15000.pt), with the
# hold guard. Everything is scored against the human reference by score_chart.py.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_mapper_dbg
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/mapper_dbg_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/mapper_dbg_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
module load anaconda3
# pydub needs ffmpeg/ffprobe for audio loading; use the shared static build (the module was empty).
for d in /hpc2ssd/softwares/ffmpeg/bin /hpc2ssd/softwares/ffmpeg; do
  if [ -x "$d/ffmpeg" ]; then export PATH="$d:$PATH"; break; fi
done
echo "ffprobe=$(command -v ffprobe)"
# Weights are prefetched on the login node; compute nodes have no internet, so stay offline.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
REPO=$HOME/vc4k/repo
MAP=$HOME/mapperatorinator
OUT=$HOME/vc4k_test/mapperator_debug
mkdir -p "$OUT" "$HOME/vc4k_test/logs"
SONGS="1359424_3618014 1423058_3021263 2012401_4187518"

# --- our models (fast, low risk) ---
cd "$REPO"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
for F in $SONGS; do
  mkdir -p "$OUT/$F/ours"
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['difficultyrating'])" "data/vc4k/samples/$F/meta.json")
  for M in dbg_ctrl formal4_15000; do
    echo "=== ours $M $F difficulty=$D ==="
    python scripts/generate.py --osu "$OSU" --ckpt "data/vc4k/out/$M.pt" \
      --out "$OUT/$F/ours/$M.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda \
      --max-hold-beats 32 2>&1 | tail -3
  done
done

# --- Mapperatorinator ---
cd "$MAP"
source .venv/bin/activate
python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())"
for F in $SONGS; do
  OSU=$(ls "$REPO/data/vc4k/samples/$F"/*.osu | head -1)
  AUDIO=$(ls "$REPO/data/vc4k/samples/$F"/audio.* | head -1)
  D=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['difficultyrating'])" "$REPO/data/vc4k/samples/$F/meta.json")
  echo "=== mapperatorinator $F difficulty=$D ==="
  mkdir -p "$OUT/$F/mapper"
  python inference.py \
    audio_path="'"$AUDIO"'" \
    output_path="'"$OUT/$F/mapper"'" \
    beatmap_path="'"$OSU"'" \
    in_context='[TIMING]' \
    gamemode=3 keycount=4 difficulty="$D" \
    seed=0 export_osz=true
  echo "exit=$?"; ls "$OUT/$F/mapper"
done

# --- score everything with the same metric code ---
cd "$REPO"
source "$HOME/vc4k/.venv/bin/activate"
echo "================ comparison (corr/ratio/quiet/rows/max_hold) ================"
for F in $SONGS; do
  M=$(ls "$OUT/$F/mapper"/*.osu "$OUT/$F/mapper"/*.osz 2>/dev/null | head -1)
  SPECS="our_best=$OUT/$F/ours/dbg_ctrl.osu our_15k=$OUT/$F/ours/formal4_15000.osu"
  [ -n "$M" ] && SPECS="$SPECS mapperatorinator=$M"
  echo "--- $F ---"
  python scripts/score_chart.py --folder "data/vc4k/samples/$F" --reference $SPECS 2>&1 | tail -8
done
echo "================ done ================"

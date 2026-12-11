#!/bin/bash
set -u
MAPPER=/root/Mapperatorinator-main
IN=/root/blind_v5/inputs
OUT=/root/blind_v5/mapper
source /root/mapper-venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p "$OUT" /root/blind_v5/logs
for DIR in "$IN"/*; do
  [ -d "$DIR" ] || continue
  F=$(basename "$DIR")
  OSU=$(ls "$DIR"/*.osu 2>/dev/null | head -1)
  [ -n "$OSU" ] || { echo "MISSING $F"; continue; }
  STAR=$(python -c "import json;print(float(json.load(open('$DIR/meta.json'))['difficultyrating']))")
  mkdir -p "$OUT/$F"
  if ls "$OUT/$F"/*.osu >/dev/null 2>&1; then echo "skip $F existing"; continue; fi
  echo "=== $F star=$STAR $(date -Is) ==="
  cd "$MAPPER" && python inference.py \
    beatmap_path="$OSU" output_path="$OUT/$F" \
    gamemode=3 difficulty="$STAR" year=2024 keycount=4 \
    in_context='[TIMING]' output_type='[MAP]' seed=0 export_osz=false \
    > "/root/blind_v5/logs/$F.mapper.log" 2>&1 || echo "FAILED $F"
  echo "done $F $(date -Is)"
done
echo "all done $(date -Is)"

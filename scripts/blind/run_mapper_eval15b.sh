#!/bin/bash
set -u
MAPPER=/root/Mapperatorinator-main
IN=/root/eval30/mapper_inputs
OUT=/root/eval30/mapper/eval15b
LOG=/root/eval30/logs
CSV=/root/eval30/mapper.csv
source /root/mapper-venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p "$OUT" "$LOG"
[ -f "$CSV" ] || echo "set,song,seconds,rc" > "$CSV"
for DIR in "$IN"/*; do
  [ -d "$DIR" ] || continue
  F=$(basename "$DIR")
  OSU=$(ls "$DIR"/*.osu 2>/dev/null | head -1)
  [ -n "$OSU" ] || { echo "MISSING $F"; continue; }
  mkdir -p "$OUT/$F"
  if ls "$OUT/$F"/*.osu >/dev/null 2>&1; then echo "skip $F existing"; continue; fi
  STAR=$(/root/miniconda3/bin/python -c "import json;print(float(json.load(open('$DIR/meta.json'))['difficultyrating']))")
  echo "=== $F star=$STAR $(date -Is) ==="
  t0=$(date +%s)
  cd "$MAPPER" && python inference.py \
    beatmap_path="$OSU" output_path="$OUT/$F" \
    gamemode=3 difficulty="$STAR" year=2024 keycount=4 \
    in_context='[TIMING]' output_type='[MAP]' seed=0 export_osz=false \
    > "$LOG/$F.mapper.log" 2>&1
  rc=$?
  t1=$(date +%s); secs=$((t1-t0))
  echo "eval15b,$F,$secs,$rc" >> "$CSV"
  echo "done $F ${secs}s rc=$rc"
done
echo "ALL_DONE $(date -Is)"

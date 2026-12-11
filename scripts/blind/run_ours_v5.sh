#!/bin/bash
set -u
REPO=/root/vc4k/repo_v7
IN=/root/blind_v5/inputs
OUT=/root/blind_v5/ours
CKPT=/root/vc4k/repo/data/vc4k/out/v5_stage2.pt
source /root/miniconda3/bin/activate base
export PYTHONPATH="$REPO/src"
mkdir -p "$OUT" /root/blind_v5/logs
for DIR in "$IN"/*; do
  [ -d "$DIR" ] || continue
  F=$(basename "$DIR")
  OSU=$(ls "$DIR"/*.osu 2>/dev/null | head -1)
  [ -n "$OSU" ] || { echo "MISSING $F"; continue; }
  STAR=$(python -c "import json;print(float(json.load(open('$DIR/meta.json'))['difficultyrating']))")
  echo "=== $F star=$STAR $(date -Is) ==="
  mkdir -p "$OUT/$F"
  cd "$REPO" && python scripts/v5/generate.py \
    --osu "$OSU" --out "$OUT/$F/ours.osu" --ckpt "$CKPT" \
    --difficulty "$STAR" --temperature 1.0 --seed 0 --device cuda \
    --max-hold-beats 32 --bar-gate 0.5 --repair-min-gap \
    > "/root/blind_v5/logs/$F.ours.log" 2>&1 || echo "FAILED $F"
  echo "done $F $(date -Is)"
done
echo "all done $(date -Is)"

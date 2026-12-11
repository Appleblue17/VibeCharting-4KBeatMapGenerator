#!/bin/bash
set -u
REPO=/root/vc4k/repo_v7
CKPT=/root/vc4k/repo/data/vc4k/out/v5_stage2.pt
E15=/root/vc4k_test/eval15_data/data/vc4k/samples
E15B=/root/vc4k_test/eval15b_data/samples
OUT=/root/eval30/ours
LOG=/root/eval30/logs
CSV=/root/eval30/gen.csv
mkdir -p "$OUT" "$LOG"
[ -f "$CSV" ] || echo "set,seed,song,seconds,notes,rc" > "$CSV"
source /root/miniconda3/bin/activate base
export PYTHONPATH="$REPO/src"
cd "$REPO" || exit 1

run_one() {
  local set=$1 seed=$2 song=$3 data=$4
  local dir="$data/$song"
  local osu
  osu=$(ls "$dir"/*.osu 2>/dev/null | head -1)
  [ -n "$osu" ] || { echo "MISSING $set $song"; return; }
  local out="$OUT/$set/seed$seed/$song"
  local log="$LOG/$set.seed$seed.$song.log"
  mkdir -p "$out"
  if [ -s "$out/pred.osu" ]; then echo "skip $set seed$seed $song"; return; fi
  local star
  star=$(python -c "import json;print(float(json.load(open('$dir/meta.json'))['difficultyrating']))")
  echo "=== $set seed=$seed $song star=$star $(date -Is) ==="
  local t0 t1 secs notes rc
  t0=$(date +%s)
  python scripts/v5/generate.py --osu "$osu" --out "$out/pred.osu" --ckpt "$CKPT" \
    --difficulty "$star" --temperature 1.0 --seed "$seed" --device cuda \
    --max-hold-beats 32 --bar-gate 0.5 --repair-min-gap > "$log" 2>&1
  rc=$?
  t1=$(date +%s); secs=$((t1-t0))
  notes=$(grep -oE 'notes [0-9]+' "$log" | tail -1 | awk '{print $2}')
  if [ -s "$out/pred.osu" ]; then
    echo "$set,$seed,$song,$secs,${notes:-0},$rc" >> "$CSV"
  else
    echo "$set,$seed,$song,$secs,0,$rc" >> "$CSV"
    echo "FAILED $set seed$seed $song rc=$rc"
  fi
  echo "done $set seed$seed $song ${secs}s notes=${notes:-?} rc=$rc"
}

for seed in 0 1 2; do
  for song in $(ls "$E15"); do run_one eval15 "$seed" "$song" "$E15"; done
done
for song in $(ls "$E15B"); do run_one eval15b 0 "$song" "$E15B"; done
echo "ALL_DONE $(date -Is)"

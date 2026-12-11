#!/bin/bash
set -u
REPO=/root/vc4k/repo_v7
CKPT=/root/vc4k/repo/data/vc4k/out/v5_stage2.pt
DATA=/root/vc4k_test/eval15_data/data/vc4k/samples
OUT=/root/eval30/ablation
LOG=/root/eval30/logs
CSV=/root/eval30/ablation.csv
mkdir -p "$OUT" "$LOG"
[ -f "$CSV" ] || echo "variant,song,seconds,notes,rc" > "$CSV"
source /root/miniconda3/bin/activate base
export PYTHONPATH="$REPO/src"
cd "$REPO" || exit 1

run_one() {
  local variant=$1 song=$2; shift 2
  local dir="$DATA/$song"
  local osu; osu=$(ls "$dir"/*.osu | head -1)
  local out="$OUT/$variant/$song"; mkdir -p "$out"
  local log="$LOG/ablation.$variant.$song.log"
  if [ -s "$out/pred.osu" ]; then echo "skip $variant $song"; return; fi
  local star; star=$(python -c "import json;print(float(json.load(open('$dir/meta.json'))['difficultyrating']))")
  echo "=== $variant $song star=$star $(date -Is) ==="
  local t0 t1 secs notes rc; t0=$(date +%s)
  python scripts/v5/generate.py --osu "$osu" --out "$out/pred.osu" --ckpt "$CKPT" \
    --difficulty "$star" --temperature 1.0 --seed 0 --device cuda \
    --max-hold-beats 32 --bar-gate 0.5 --repair-min-gap "$@" > "$log" 2>&1
  rc=$?; t1=$(date +%s); secs=$((t1-t0))
  notes=$(grep -oE 'notes [0-9]+' "$log" | tail -1 | awk '{print $2}')
  if [ -s "$out/pred.osu" ]; then echo "$variant,$song,$secs,${notes:-0},$rc" >> "$CSV"; else echo "$variant,$song,$secs,0,$rc" >> "$CSV"; fi
  echo "done $variant $song ${secs}s notes=${notes:-?} rc=$rc"
}

for song in $(ls "$DATA"); do
  run_one gate0 "$song" --bar-gate 0
  run_one repair_off "$song" --no-repair-min-gap
  run_one holdguard_off "$song" --max-hold-beats 0
done
echo "ALL_DONE $(date -Is)"

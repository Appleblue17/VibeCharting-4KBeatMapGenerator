#!/bin/bash
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_blind_v5
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/blind_v5/logs/blind_v5_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/blind_v5/logs/blind_v5_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

set -u
HOME_DIR="$HOME"
REPO="$HOME_DIR/vc4k/repo_v5"
IN="$HOME_DIR/vc4k_test/blind_v5/inputs"
OUT="$HOME_DIR/vc4k_test/blind_v5"
CKPT="$HOME_DIR/vc4k/backups/2026-12-10/models/v5_stage2.pt"
MAPPER="$HOME_DIR/mapperatorinator"
export PATH="$HOME_DIR/vc4k/.venv/bin:$MAPPER/.venv/bin:$PATH"

mkdir -p "$OUT/mapper" "$OUT/ours" "$OUT/logs"
echo "host=$(hostname) start=$(date -Is)"
nvidia-smi -L

for DIR in "$IN"/*; do
  [ -d "$DIR" ] || continue
  F=$(basename "$DIR")
  OSU=$(ls "$DIR"/*.osu 2>/dev/null | head -1)
  if [ -z "$OSU" ]; then echo "MISSING osu $F"; continue; fi
  STAR=$(cd "$REPO" && python -c "import json;print(float(json.load(open('$DIR/meta.json'))['difficultyrating']))")
  mkdir -p "$OUT/mapper/$F" "$OUT/ours/$F"
  echo "=== $F star=$STAR $(date -Is) ==="

  ( cd "$MAPPER" && "$MAPPER/.venv/bin/python" inference.py \
      beatmap_path="$OSU" \
      output_path="$OUT/mapper/$F" \
      gamemode=3 difficulty="$STAR" year=2024 keycount=4 \
      in_context='[TIMING]' output_type='[MAP]' seed=0 export_osz=false ) \
    > "$OUT/logs/$F.mapper.log" 2>&1 || echo "MAPPER_FAILED $F"

  MAPPER_OSU=$(ls -t "$OUT/mapper/$F"/*.osu 2>/dev/null | head -1)
  if [ -z "$MAPPER_OSU" ]; then echo "MISSING mapper $F"; fi

  ( cd "$REPO" && PYTHONPATH=src "$HOME_DIR/vc4k/.venv/bin/python" scripts/v5/generate.py \
      --osu "$OSU" --out "$OUT/ours/$F/ours.osu" --ckpt "$CKPT" \
      --difficulty "$STAR" --temperature 1.0 --seed 0 --device cuda \
      --max-hold-beats 32 --bar-gate 0.5 --repair-min-gap ) \
    > "$OUT/logs/$F.ours.log" 2>&1 || echo "OURS_FAILED $F"

  echo "done $F $(date -Is)"
done

echo "all done $(date -Is)"
ls -l "$OUT/ours" "$OUT/mapper" | head -40

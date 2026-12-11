#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
REMOTE=${REMOTE:?set REMOTE=user@host for the V100 box}
SSH=${SSH:-ssh}
mkdir -p exports/eval30/ours exports/eval30/mapper exports/eval30/ablation
rsync -az -e "$SSH" "$REMOTE:/root/eval30/ours/" exports/eval30/ours/
rsync -az -e "$SSH" "$REMOTE:/root/eval30/mapper/" exports/eval30/mapper/
rsync -az -e "$SSH" "$REMOTE:/root/eval30/ablation/" exports/eval30/ablation/ 2>/dev/null || true
rsync -az -e "$SSH" "$REMOTE:/root/eval30/gen.csv" exports/eval30/gen.csv 2>/dev/null || true
rsync -az -e "$SSH" "$REMOTE:/root/eval30/mapper.csv" exports/eval30/mapper.csv 2>/dev/null || true
rsync -az -e "$SSH" "$REMOTE:/root/eval30/ablation.csv" exports/eval30/ablation.csv 2>/dev/null || true
echo '=== MSD ==='
node scripts/eval30/score_msd.mjs exports/eval30 exports/eval30/msd.csv
echo '=== audit ==='
PYTHONPATH=src .venv/bin/python scripts/eval30/audit.py --root exports/eval30 --out exports/eval30/audit.csv
echo '=== summary ==='
.venv/bin/python scripts/eval30/summarize.py
if [ -d exports/eval30/ablation ]; then
  echo '=== ablation ==='
  .venv/bin/python scripts/eval30/audit_ablation.py
fi

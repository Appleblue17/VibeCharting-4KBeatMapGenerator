#!/bin/bash
set -u
cd /root/vc4k/repo_bargate || exit 1
OUT=/root/vc4k/barfix/eval15energy
mkdir -p "$OUT"
SONGS="1072867_2245375 1128596_2357883 1307846_2711344 1347618_2790753 1359424_2813040 1386965_2864883 1429714_2943194 1557840_3182324 1602476_3272578 1638216_3343805 1677199_4399292 2019520_5130443 2163301_4562249 415886_901049 642016_1361219"
for id in $SONGS; do
  dir=/root/vc4k/repo/data/vc4k/samples/$id
  osu=$(ls "$dir"/*.osu | head -1)
  diff=$(/root/miniconda3/bin/python -c "import json;print(json.load(open('$dir/meta.json'))['difficultyrating'])")
  echo "== $id diff $diff"
  PYTHONPATH=src /root/miniconda3/bin/python scripts/v5/generate.py \
    --osu "$osu" --out "$OUT/$id.osu" \
    --ckpt /root/vc4k/repo/data/vc4k/out/v5_stage2.pt \
    --difficulty "$diff" --temperature 1.0 --seed 0 --device cuda \
    --no-repair-min-gap --bar-gate 0.5 || echo "FAILED $id"
done
echo ALL_DONE
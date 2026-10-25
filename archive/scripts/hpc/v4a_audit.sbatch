#!/bin/bash
# v4a evaluation: 30-song audit at the dataset difficulty, then a third blind round with a new
# A/B/C label shuffle. Runs after the formal fine-tune.
# Submit: scripts/hpc/ssh.sh 'sbatch --dependency=afterany:13260067 ~/vc4k/repo/scripts/hpc/v4a_audit.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_v4aaudit
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a_audit_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v4a_audit_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/v4a"
rm -rf "$OUT"; mkdir -p "$OUT"
[ -f data/vc4k/out/v4a_plan.pt ] || { echo "missing v4a_plan.pt; formal run did not finish"; exit 1; }

python - <<'PY' > /tmp/v4a_specs.txt
import json, pathlib
songs = """1072867_2245375 1128596_2422800 1307846_2711344 1347618_2790753 1359424_3618014
1386965_2864883 1429714_3086631 1557840_3182325 1602476_3272578 1638216_3344055
1677199_4399292 1736080_3548186 1921040_3973406 1925249_4138088 1961221_4064579
1984411_4121559 2019520_5130443 2021201_4209296 2163301_4562249 2170099_4579796
2347454_5109529 272785_640821 415886_901049 424743_952615 434405_937378
587439_1243935 598277_1266266 642016_1361219 829383_1921554 928232_1938851""".split()
root = pathlib.Path.home() / "vc4k/repo/data/vc4k/samples"
for song in songs:
    meta = json.load(open(root / song / "meta.json"))
    print(song, meta["difficultyrating"])
PY

while read -r F D; do
  mkdir -p "$OUT/$F"
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  echo "== $F d=$D =="
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v4a_plan.pt \
    --out "$OUT/$F/v4a.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
    --device cuda --max-hold-beats 32 --version "v4a d$D" 2>&1 | tail -1
done < /tmp/v4a_specs.txt

echo "================ 30-song audit ================"
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python \
  scripts/hpc/audit_compare.py --ours-root "$OUT" --ours-name v4a.osu \
  --base-root "$HOME/vc4k_test/v3" --base-name v3.osu

echo "================ blind round 3 ================"
BOUT="$HOME/vc4k_test/blind_v4a"
rm -rf "$BOUT"; mkdir -p "$BOUT"
for spec in "587439_1243935:1.14:0" "2347454_5109529:2.50:0" \
            "642016_1361219:4.24:0" "1677199_4399292:5.62:1"; do
  F=$(echo "$spec" | cut -d: -f1); D=$(echo "$spec" | cut -d: -f2); SEED=$(echo "$spec" | cut -d: -f3)
  mkdir -p "$BOUT/$F/ours"
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  echo "== $F d=$D seed=$SEED =="
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v4a_plan.pt \
    --out "$BOUT/$F/ours/v4a.osu" --difficulty "$D" --temperature 1.0 --seed "$SEED" \
    --device cuda --max-hold-beats 32 --version "v4a d$D" 2>&1 | tail -1
done

PYTHONPATH="$HOME/vc4k/repo/src" python scripts/hpc/make_blind.py \
  --out "$BOUT" --ours-root "$BOUT" --ours-name v4a.osu --salt v4a \
  --song "587439_1243935:Noi" \
  --song "2347454_5109529:Heat_Abnormal" \
  --song "642016_1361219:Tenkai_Rising" \
  --song "1677199_4399292:Shoujo_A"
ls -la "$BOUT"/*.osz
echo "================ done ================"

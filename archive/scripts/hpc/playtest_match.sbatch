#!/bin/bash
# Re-generate our playtest charts at a lowered target so the achieved star rating matches the human.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_pt_match
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/pt_match_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/pt_match_%j.err
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
export TQDM_DISABLE=1
REPO=$HOME/vc4k/repo
OUT=$HOME/vc4k_test/mapperator_full
SONGS="1961221_4064579 587439_1243935 1602476_3272578 2021201_4209296 415886_901049"
cd "$REPO"
source "$HOME/vc4k/.venv/bin/activate"
for F in $SONGS; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  H=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['difficultyrating'])" "data/vc4k/samples/$F/meta.json")
  mkdir -p "$OUT/$F/ours_search"
  for OFF in 0.5 1.0 1.5 2.0 2.5 3.0; do
    T=$(python -c "print(max(0.5, $H - $OFF))")
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_ctrl.pt \
      --out "$OUT/$F/ours_search/target_$T.osu" --difficulty "$T" --temperature 1.0 --seed 0 \
      --device cuda --max-hold-beats 32 >/dev/null 2>&1
    echo "gen $F target=$T exit=$?"
  done
done

echo "================ select matched target ================"
source "$HOME/mapperatorinator/.venv/bin/activate"
python - <<'PY'
from pathlib import Path
import shutil
from rosu_pp_py import Beatmap, Difficulty
REPO = Path.home() / "vc4k/repo"
OUT = Path.home() / "vc4k_test/mapperator_full"
SONGS = ["1961221_4064579", "587439_1243935", "1602476_3272578",
         "2021201_4209296", "415886_901049"]

def stars(path):
    return Difficulty().calculate(Beatmap(path=str(path))).stars

for folder in SONGS:
    human = stars(next((REPO / "data/vc4k/samples" / folder).glob("*.osu")))
    cands = sorted((OUT / folder / "ours_search").glob("*.osu"))
    scored = sorted((abs(stars(c) - human), str(stars(c)), c) for c in cands)
    _, achieved, path = scored[0]
    shutil.copy(path, OUT / folder / "ours_match.osu")
    print("%-18s human %.2f -> matched %s (target file %s)" % (
        folder, human, achieved, path.name), flush=True)
PY
echo "================ done ================"

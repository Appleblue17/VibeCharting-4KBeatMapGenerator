#!/bin/bash
# Search lowered targets for replacement playtest candidates.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_pt_match2
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/pt_match2_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/pt_match2_%j.err
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
export TQDM_DISABLE=1
REPO=$HOME/vc4k/repo
OUT=$HOME/vc4k_test/mapperator_full
SONGS="829383_1921554 2163301_4562249 1307846_2711344"
cd "$REPO"
source "$HOME/vc4k/.venv/bin/activate"
for F in $SONGS; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  H=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['difficultyrating'])" "data/vc4k/samples/$F/meta.json")
  mkdir -p "$OUT/$F/ours_search"
  for OFF in 1.0 1.5 2.0 2.5 3.0 3.5; do
    T=$(python -c "print(max(0.5, $H - $OFF))")
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_ctrl.pt \
      --out "$OUT/$F/ours_search/target_$T.osu" --difficulty "$T" --temperature 1.0 --seed 0 \
      --device cuda --max-hold-beats 32 >/dev/null 2>&1
    echo "gen $F target=$T exit=$?"
  done
done
echo "================ candidate SR curves ================"
source "$HOME/mapperatorinator/.venv/bin/activate"
python - <<'PY'
from pathlib import Path
from rosu_pp_py import Beatmap, Difficulty
REPO = Path.home() / "vc4k/repo"
OUT = Path.home() / "vc4k_test/mapperator_full"
for folder in ["829383_1921554", "2163301_4562249", "1307846_2711344"]:
    human = Difficulty().calculate(Beatmap(path=str(next((REPO/"data/vc4k/samples"/folder).glob("*.osu"))))).stars
    best = None
    print("===", folder, "human %.2f" % human)
    for c in sorted((OUT/folder/"ours_search").glob("*.osu")):
        s = Difficulty().calculate(Beatmap(path=str(c))).stars
        print("   %-30s SR %.2f" % (c.name, s))
        if best is None or abs(s - human) < abs(best[0] - human):
            best = (s, c)
    print("   BEST %.2f  %s" % (best[0], best[1].name))
PY
echo "================ done ================"

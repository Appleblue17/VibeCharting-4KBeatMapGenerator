from pathlib import Path
from rosu_pp_py import Beatmap, Difficulty
REPO = Path.home() / "vc4k/repo"
OUT = Path.home() / "vc4k_test/mapperator_full"
for folder in ["1961221_4064579", "415886_901049"]:
    human = Difficulty().calculate(Beatmap(path=str(next((REPO/"data/vc4k/samples"/folder).glob("*.osu"))))).stars
    print("===", folder, "human %.2f" % human)
    for c in sorted((OUT/folder/"ours_search").glob("*.osu")):
        s = Difficulty().calculate(Beatmap(path=str(c))).stars
        print("   %-42s SR %.2f" % (c.name, s))

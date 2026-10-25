import sys
from rosu_pp_py import Beatmap, Difficulty
for path in sys.argv[1:]:
    beatmap = Beatmap(path=path)
    result = Difficulty().calculate(beatmap)
    print(path.split("/")[-1], round(float(result.stars), 3))

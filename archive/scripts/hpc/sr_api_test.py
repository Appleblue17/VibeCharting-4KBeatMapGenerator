from pathlib import Path
from rosu_pp_py import Beatmap, Difficulty
p = Path.home() / "vc4k/repo/data/vc4k/samples/1961221_4064579"
f = next(p.glob("*.osu"))
b = Beatmap(path=str(f))
print("mode", b.mode)
for label, fn in [("stars", lambda: Difficulty().stars(b)),
                  ("calculate", lambda: Difficulty().calculate(b).stars),
                  ("calc_mode", lambda: Difficulty(mode=3).calculate(b).stars)]:
    try:
        print(label, fn())
    except Exception as exc:
        print(label, "ERR", repr(exc)[:200])

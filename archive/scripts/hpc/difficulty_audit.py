import glob, statistics as st
from pathlib import Path
from rosu_pp_py import Beatmap, Difficulty

def stars(path):
    return float(Difficulty().calculate(Beatmap(path=str(path))).stars)

repo = Path.home() / "vc4k/repo"
run = Path.home() / "vc4k_test/mapperator_ft1500"
rows = []
for d in sorted(run.iterdir()):
    ours = d / "ours" / "ft1500.osu"
    human = sorted((repo / "data/vc4k/samples" / d.name).glob("*.osu"))
    if not ours.exists() or not human:
        continue
    h = stars(human[0]); o = stars(ours)
    rows.append((d.name, h, o, o - h))
for name, h, o, e in rows:
    print("%-18s target %5.2f  ours %5.2f  err %+5.2f" % (name, h, o, e))
errs = [r[3] for r in rows]
xs = [r[1] for r in rows]; ys = [r[2] for r in rows]
mx, my = st.mean(xs), st.mean(ys)
cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / len(xs)
r = cov / (st.pstdev(xs) * st.pstdev(ys))
print("n %d  mean err %+.2f  mean abs err %.2f  sd %.2f  corr %.3f  slope %.2f" % (
    len(rows), st.mean(errs), st.mean(abs(e) for e in errs), st.pstdev(errs), r, cov / st.pvariance(xs)))

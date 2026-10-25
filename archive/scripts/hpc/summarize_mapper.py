import re, statistics as st
from pathlib import Path
log = Path.home() / "vc4k_test/logs/mapper_full_13075859.out"
text = log.read_text(errors="ignore")
text = text.split("comparison")[-1]
rows = {}
song = None
for raw in text.replace("\r", "\n").splitlines():
    line = raw.strip()
    m = re.match(r"^--- (\S+) ---$", line)
    if m:
        song = m.group(1); continue
    m = re.match(r"^(our_best|our_15k|mapperatorinator)\s+([-+][\d.]+)\s+([\d.]+)\s+([\d.]+)%\s+(\d+)\s+(\d+)\s+([\d.]+)$", line)
    if m and song:
        rows.setdefault(m.group(1), {})[song] = dict(corr=float(m.group(2)), ratio=float(m.group(3)),
            quiet=float(m.group(4)), rows=int(m.group(5)), notes=int(m.group(6)), maxhold=float(m.group(7)))
songs = sorted(set().union(*[set(v) for v in rows.values()]))
print("songs in table:", len(songs))
def series(name, key):
    return [rows[name][s][key] for s in songs if s in rows[name]]
for name in ("our_best", "our_15k", "mapperatorinator"):
    c = series(name, "corr")
    print("%-16s n=%d mean corr %+.3f  mean rows %.0f  mean quiet %.1f%%  mean maxhold %.1f" % (
        name, len(c), st.mean(c), st.mean(series(name, "rows")),
        100*st.mean(series(name, "quiet")), st.mean(series(name, "maxhold"))))
def paired(a, b):
    xs = [rows[a][s]["corr"] - rows[b][s]["corr"] for s in songs if s in rows[a] and s in rows[b]]
    n = len(xs); mean = st.mean(xs); sd = st.stdev(xs); t = mean / (sd / n**0.5)
    wins = sum(1 for x in xs if x > 0)
    print("%s - %s: mean %+.3f  t=%.2f  n=%d  wins %d/%d" % (a, b, mean, t, n, wins, n))
paired("our_best", "mapperatorinator")
paired("our_15k", "mapperatorinator")
paired("our_best", "our_15k")
# per-song winner by corr
wins = {"our_best":0,"our_15k":0,"mapperatorinator":0}
for s in songs:
    vals = {n: rows[n][s]["corr"] for n in rows if s in rows[n]}
    wins[max(vals, key=vals.get)] += 1
print("corr winners:", wins)
print("mapper maxhold>50 beats:", [(s, rows["mapperatorinator"][s]["maxhold"]) for s in songs if rows["mapperatorinator"][s]["maxhold"] > 50])

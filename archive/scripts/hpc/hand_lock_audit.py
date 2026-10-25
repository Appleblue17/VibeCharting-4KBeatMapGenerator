import sys, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path.home() / "vc4k/repo/src"))
from vc4k.osu import load
from vc4k.timing import TimingSchedule

def longest_hand(path, cols):
    b = load(path); s = TimingSchedule.from_beatmap(b)
    rows = {}
    for o in b.hit_objects:
        rows.setdefault(round(o.time, 2), set()).add(b.column_of(o))
    times = sorted(rows)
    best = 0.0; cur = None
    for t in times:
        c = rows[t]
        if c and c <= cols:
            if cur is None: cur = [t, t]
            else: cur[1] = t
        else:
            if cur: best = max(best, s.beat_at(cur[1]) - s.beat_at(cur[0]))
            cur = None
    if cur: best = max(best, s.beat_at(cur[1]) - s.beat_at(cur[0]))
    return best

run = Path.home() / "vc4k_test/mapperator_ft1500"
repo = Path.home() / "vc4k/repo"
rows = []
for d in sorted(run.iterdir()):
    ours = d / "ours" / "ft1500.osu"
    human = sorted((repo / "data/vc4k/samples" / d.name).glob("*.osu"))
    if not ours.exists() or not human:
        continue
    o = max(longest_hand(ours, {2, 3}), longest_hand(ours, {0, 1}))
    h = max(longest_hand(human[0], {2, 3}), longest_hand(human[0], {0, 1}))
    rows.append((d.name, o, h))
for name, o, h in sorted(rows, key=lambda r: -r[1])[:10]:
    print("%-18s ours %6.1f beats   human %5.1f" % (name, o, h))
allours = [r[1] for r in rows]; allhuman = [r[2] for r in rows]
print("n %d  ours mean %.1f  max %.1f  >8 beats: %d   human mean %.1f  max %.1f" % (
    len(rows), st.mean(allours), max(allours), sum(1 for x in allours if x > 8),
    st.mean(allhuman), max(allhuman)))

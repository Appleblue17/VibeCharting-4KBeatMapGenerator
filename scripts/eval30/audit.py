#!/usr/bin/env python3
"""Audit eval30 charts: star, texture, hold, repetition, one-hand, bar coverage."""
from __future__ import annotations
import argparse, csv, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from rosu_pp_py import Beatmap, Difficulty
from vc4k.osu import load
from vc4k.timing import TimingSchedule

E15 = '1072867_2245375 1128596_2357883 1307846_2711344 1347618_2790753 1359424_2813040 1386965_2864883 1429714_2943194 1557840_3182324 1602476_3272578 1638216_3343805 1677199_4399292 2019520_5130443 2163301_4562249 415886_901049 642016_1361219'.split()
E15B = '1736080_3548185 1921040_3973404 1925249_3975158 1961221_4064579 1984411_4121558 2021201_4209293 2170099_4579793 2347454_5109529 272785_640821 424743_951048 434405_936047 587439_1243935 598277_1264648 829383_1737654 928232_1938851'.split()
SETS = {'eval15': E15, 'eval15b': E15B}

def stars(path):
    return float(Difficulty().calculate(Beatmap(path=str(path))).stars)

def rows_of(bm):
    rows = {}
    for obj in bm.hit_objects:
        rows.setdefault(round(obj.time, 3), set()).add(bm.column_of(obj))
    return rows

def longest_hand(bm, sch, cols):
    rows = rows_of(bm); best = 0.0; cur = None
    for t in sorted(rows):
        cells = rows[t]
        if cells and cells <= cols:
            cur = [t, t] if cur is None else [cur[0], t]
        else:
            if cur: best = max(best, sch.beat_at(cur[1]) - sch.beat_at(cur[0]))
            cur = None
    if cur: best = max(best, sch.beat_at(cur[1]) - sch.beat_at(cur[0]))
    return best

def ident_run(rows, times):
    best = run = 1; prev = None
    for t in times:
        key = tuple(sorted(rows[t]))
        run = run + 1 if key == prev else 1
        prev = key; best = max(best, run)
    return best

def rep(rows, times, sch, threshold):
    beats = [sch.beat_at(t) for t in times]; total = hits = 0
    for i in range(1, len(times)):
        gap = beats[i] - beats[i - 1]
        if 0 < gap <= threshold:
            total += 1
            hits += 1 if rows[times[i]] & rows[times[i - 1]] else 0
    return hits / max(total, 1)

def metrics(path):
    bm = load(path); sch = TimingSchedule.from_beatmap(bm)
    rows = rows_of(bm); times = sorted(rows)
    bar_pos = {t: sch.bar_and_beat(sch.beat_at(t)) for t in times}
    bars = [bar_pos[t][0] for t in times]
    first, last = min(bars), max(bars)
    n_bars = last - first + 1
    cells = sum(len(rows[t]) for t in times)
    hold_objs = [o for o in bm.hit_objects if o.is_hold and o.end_time and o.end_time > o.time]
    holds = len(hold_objs)
    max_hold = max((sch.beat_at(o.end_time) - sch.beat_at(o.time) for o in hold_objs), default=0.0)
    jacks = 0
    for col in range(4):
        own = sorted(sch.beat_at(t) for t in times if col in rows[t])
        jacks += sum(1 for a, b in zip(own, own[1:]) if b - a <= 0.25)
    ends = []
    for bar in range(first, last + 1):
        pos = [bar_pos[t][1] for t in times if bar_pos[t][0] == bar]
        if pos:
            ends.append(max(pos) / sch.meter_of_bar(bar))
    return {
        'notes': len(bm.hit_objects), 'rows': len(times), 'bars': n_bars,
        'rows_bar': len(times) / n_bars, 'cells_row': cells / len(times),
        'hold': holds / len(bm.hit_objects), 'max_hold': max_hold, 'jack': jacks / cells,
        'onehand': max(longest_hand(bm, sch, {0, 1}), longest_hand(bm, sch, {2, 3})),
        'ident': ident_run(rows, times), 'rep25': rep(rows, times, sch, .25),
        'early50': sum(e < .5 for e in ends) / max(len(ends), 1), 'stars': stars(path),
    }

def load_msd(path):
    out = {}
    if not path.exists(): return out
    with path.open() as f:
        for row in csv.DictReader(f):
            out[row['path']] = float(row['Overall'])
    return out

def find_one(folder):
    files = sorted(Path(folder).glob('*.osu'))
    return files[0] if files else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='exports/eval30')
    ap.add_argument('--out', default='exports/eval30/audit.csv')
    args = ap.parse_args()
    root = Path(args.root)
    msd = load_msd(root / 'msd.csv')
    rows = []
    for split, songs in SETS.items():
        for song in songs:
            hp = find_one(root / 'human' / split / song)
            if hp is None: continue
            h = metrics(hp)
            for seed in (0, 1, 2):
                op = root / 'ours' / split / f'seed{seed}' / song / 'pred.osu'
                if not op.exists(): continue
                o = metrics(op)
                rows.append({'split': split, 'seed': seed, 'song': song, 'system': 'ours', **o, 'target': h['stars'], 'msd': msd.get(str(op.relative_to(root)), ''), 'path': str(op.relative_to(root))})
            mp = find_one(root / 'mapper' / split / song)
            if mp is not None:
                m = metrics(mp)
                rows.append({'split': split, 'seed': 0, 'song': song, 'system': 'mapper', **m, 'target': h['stars'], 'msd': msd.get(str(mp.relative_to(root)), ''), 'path': str(mp.relative_to(root))})
            rows.append({'split': split, 'seed': 0, 'song': song, 'system': 'human', **h, 'target': h['stars'], 'msd': msd.get(str(hp.relative_to(root)), ''), 'path': str(hp.relative_to(root))})
    fields = ['split', 'seed', 'song', 'system', 'target', 'stars', 'msd', 'notes', 'rows', 'bars', 'rows_bar', 'cells_row', 'hold', 'max_hold', 'jack', 'onehand', 'ident', 'rep25', 'early50', 'path']
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print('wrote', out, 'rows', len(rows))

if __name__ == '__main__': main()

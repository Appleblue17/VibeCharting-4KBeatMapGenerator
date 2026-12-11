#!/usr/bin/env python3
"""Aggregate ablation variants against the eval15 seed0 baseline."""
from __future__ import annotations
import csv, json, sys, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit

ROOT = Path('exports/eval30')
SONGS = audit.E15
VARIANTS = ('gate0', 'repair_off', 'holdguard_off')

def one(path, target):
    m = audit.metrics(path)
    m['dstar'] = m['stars'] - target
    return m

def agg(rows):
    return {
        'n': len(rows),
        'star_abs': st.mean(abs(r['dstar']) for r in rows),
        'star_signed': st.mean(r['dstar'] for r in rows),
        'hold': st.mean(r['hold'] for r in rows),
        'max_hold': max(r['max_hold'] for r in rows),
        'ident_max': max(r['ident'] for r in rows),
        'one_max': max(r['onehand'] for r in rows),
        'rep25': st.mean(r['rep25'] for r in rows),
        'early50': st.mean(r['early50'] for r in rows),
        'notes': st.mean(r['notes'] for r in rows),
    }

def main():
    out = []
    base = []
    for song in SONGS:
        hp = audit.find_one(ROOT/'human'/'eval15'/song)
        target = audit.stars(hp)
        bp = ROOT/'ours'/'eval15'/'seed0'/song/'pred.osu'
        if bp.exists():
            base.append({'variant': 'gate0.5', 'song': song, **one(bp, target)})
        for v in VARIANTS:
            p = ROOT/'ablation'/v/song/'pred.osu'
            if p.exists(): out.append({'variant': v, 'song': song, **one(p, target)})
    rows = base + out
    with (ROOT/'ablation.csv').open('w', newline='') as f:
        fields = ['variant','song','dstar','stars','notes','hold','max_hold','ident','onehand','rep25','early50']
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, '') for k in fields})
    summary = {}
    for v in ('gate0.5',) + VARIANTS:
        rr = [r for r in rows if r['variant']==v]
        if rr: summary[v] = agg(rr)
    (ROOT/'ablation_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == '__main__': main()

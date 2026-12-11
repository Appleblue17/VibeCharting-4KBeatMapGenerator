#!/usr/bin/env python3
"""Summarise eval30 audit.csv into paper tables."""
from __future__ import annotations
import csv, json, math, statistics as st
from pathlib import Path

ROOT = Path('exports/eval30')

def read_csv(name):
    p = ROOT / name
    if not p.exists(): return []
    with p.open() as f: return list(csv.DictReader(f))

def f(row, key):
    v = row.get(key, '')
    return float(v) if v not in ('', None) else None

def slope(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x-mx)*(y-my) for x, y in zip(xs, ys))
    den = sum((x-mx)**2 for x in xs)
    return num/den if den else float('nan')

def agg(rows):
    ok = [r for r in rows if r]
    if not ok: return {}
    ds = [g['stars'] - g['target'] for g in ok]
    ms = [abs(g['msd']-g['human_msd']) for g in ok if g['msd'] is not None and g['human_msd'] is not None]
    return {
        'n': len(ok),
        'star_signed': st.mean(ds),
        'star_abs': st.mean(abs(x) for x in ds),
        'star_slope': slope([g['target'] for g in ok], [g['stars'] for g in ok]),
        'msd_abs': st.mean(ms) if ms else None,
        'hold': st.mean(g['hold'] for g in ok),
        'ident_mean': st.mean(g['ident'] for g in ok),
        'ident_max': max(g['ident'] for g in ok),
        'one_mean': st.mean(g['onehand'] for g in ok),
        'one_max': max(g['onehand'] for g in ok),
        'rep25': st.mean(g['rep25'] for g in ok),
        'early50': st.mean(g['early50'] for g in ok),
        'notes': st.mean(g['notes'] for g in ok),
    }

def fmt(x, nd=2):
    return '--' if x is None else f'{x:.{nd}f}'

def show(name, a):
    if not a: print(name, 'MISSING'); return
    print(f"{name:12s} n={a['n']:2d} star {a['star_signed']:+.2f}/{a['star_abs']:.2f} slope {a['star_slope']:.2f} "
          f"MSD {fmt(a['msd_abs'])} hold {a['hold']:.3f} ident {a['ident_mean']:.2f}/{a['ident_max']} "
          f"one {a['one_mean']:.2f}/{a['one_max']:.1f} rep {a['rep25']:.3f} early50 {a['early50']:.3f}")

def main():
    audit = read_csv('audit.csv')
    human = {(r['split'], r['song']): (f(r,'stars'), f(r,'msd')) for r in audit if r['system']=='human'}
    for r in audit:
        r['target'] = human[(r['split'], r['song'])][0]
        r['human_msd'] = human[(r['split'], r['song'])][1]
        r['seed'] = int(r['seed'])
        r['stars'] = f(r,'stars'); r['msd'] = f(r,'msd'); r['hold']=f(r,'hold')
        r['ident']=f(r,'ident'); r['onehand']=f(r,'onehand'); r['rep25']=f(r,'rep25')
        r['early50']=f(r,'early50'); r['notes']=f(r,'notes')
    print('=== 30-song main (seed 0) ===')
    for sys in ('human','mapper','ours'):
        rows = [r for r in audit if r['system']==sys and r['seed']==0]
        show(sys, agg(rows))
    print()
    print('=== eval15 seeds ===')
    seed_aggs = []
    for seed in (0,1,2):
        rows = [r for r in audit if r['system']=='ours' and r['split']=='eval15' and r['seed']==seed]
        a = agg(rows); seed_aggs.append(a); show(f'seed{seed}', a)
    keys = ['star_abs','msd_abs','hold','ident_max','one_max','rep25']
    parts = []
    for k in keys:
        vals = [a[k] for a in seed_aggs if a.get(k) is not None]
        parts.append(f"{k}={st.mean(vals):.3f}" if vals else f"{k}=--")
    print('mean+-sd:', ', '.join(parts))
    print()
    print('=== ablation (eval15 seed0) ===')
    variants = {'gate0.5': [r for r in audit if r['system']=='ours' and r['split']=='eval15' and r['seed']==0]}
    for name in ('gate0','repair_off','holdguard_off'):
        rows = []
        for song in sorted({r['song'] for r in audit if r['split']=='eval15'}):
            p = ROOT/'ablation'/name/song/'pred.osu'
            if p.exists():
                # metrics are recomputed by a separate pass below
                rows.append(song)
        variants[name] = rows
    # placeholder: ablation metrics are written by evaluate_ablation.py
    if (ROOT/'ablation_summary.json').exists():
        print((ROOT/'ablation_summary.json').read_text())

if __name__ == '__main__': main()

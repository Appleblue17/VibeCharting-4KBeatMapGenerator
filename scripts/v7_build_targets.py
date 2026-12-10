#!/usr/bin/env python3
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/root/vc4k/repo_v6/src")
from vc4k.osu import load

base = np.load("/root/vc4k/repo_v6/msd_targets_8k.npz")
songs = [str(s) for s in base["songs"]]
samples = Path("/root/autodl-tmp/v6_data/samples")
hold = np.zeros(len(songs), dtype=np.float32)
hold_rows = np.zeros(len(songs), dtype=np.float32)
missing = []
for i, song in enumerate(songs):
    osus = sorted((samples / song).glob("*.osu"))
    if not osus:
        missing.append(song); continue
    bm = load(osus[0])
    n = len(bm.hit_objects)
    h = sum(1 for o in bm.hit_objects if o.is_hold and o.end_time and o.end_time > o.time)
    times = {}
    for o in bm.hit_objects:
        times.setdefault(round(o.time, 3), []).append(o)
    hr = sum(1 for objs in times.values() if any(o.is_hold for o in objs))
    hold[i] = h / max(n, 1)
    hold_rows[i] = hr / max(len(times), 1)
    if (i + 1) % 1000 == 0:
        print("done", i + 1, flush=True)
print("missing", len(missing), missing[:5])
for name, a in [("hold", hold), ("hold_rows", hold_rows)]:
    print(name, "mean", float(a.mean()), "std", float(a.std()), "min", float(a.min()),
          "max", float(a.max()))
out = "/root/vc4k/repo_v7/v7_targets.npz"
Path(out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out,
    songs=base["songs"], msd=base["msd"], raw=base["raw"],
    hold=hold, hold_rows=hold_rows,
    feature_names=np.asarray(["Overall","Stream","Jumpstream","Handstream","Stamina",
                              "JackSpeed","Chordjack","Technical","HoldRatio"]),
    overall_mean=base["overall_mean"], overall_std=base["overall_std"],
    residual_coefs=base["residual_coefs"])
print("wrote", out)

"""Aggregate the fine-tune probe: <root>/<arm>/<ckpt>/<dtag>/<seed>/<song>.osu."""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v3_compare import metrics

root = Path(sys.argv[1])
groups = defaultdict(list)
for path in sorted(root.glob("*/*/*/*/*.osu")):
    arm, ckpt, dtag, seed, _ = path.relative_to(root).parts
    record = metrics(path)
    record.update({"arm": arm, "ckpt": ckpt, "dtag": dtag, "seed": seed,
                   "song": path.stem, "path": str(path)})
    groups[(arm, ckpt, dtag)].append(record)

print("%-4s %-14s %-4s %3s | %6s %6s %6s %5s %6s %6s %6s" % (
    "arm", "ckpt", "d", "n", "stars", "hand_m", "hand_x", ">8", "jack", "dens_sd", "notes"))
for key in sorted(groups):
    group = groups[key]
    hands = [max(r["run_l"], r["run_r"]) for r in group]
    print("%-4s %-14s %-4s %3d | %6.2f %6.2f %6.1f %5d %6.3f %6.2f %6.0f" % (
        key[0], key[1], key[2], len(group),
        sum(r["stars"] for r in group) / len(group),
        sum(hands) / len(hands), max(hands), sum(1 for h in hands if h > 8),
        sum(r["jack"] for r in group) / len(group),
        sum(r["density_sd"] for r in group) / len(group),
        sum(r["notes"] for r in group) / len(group)))

print()
print("per-song detail (all runs):")
print("%-4s %-14s %-4s %-2s %-18s %6s %6s %6s %6s" % (
    "arm", "ckpt", "d", "sd", "song", "stars", "run_l", "run_r", "dens"))
for key in sorted(groups):
    for r in groups[key]:
        print("%-4s %-14s %-4s %-2s %-18s %6.2f %6.1f %6.1f %6.2f" % (
            r["arm"], r["ckpt"], r["dtag"], r["seed"], r["song"],
            r["stars"], r["run_l"], r["run_r"], r["density_sd"]))

"""Print chart metrics for the v3 probe tree: <root>/<song>/<kind>.osu."""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v3_compare import metrics

root = Path(sys.argv[1])
records = []
for path in sorted(root.glob("*/*.osu")):
    record = metrics(path)
    record["song"] = path.parent.name
    record["kind"] = path.stem
    records.append(record)

print("%-18s %-12s %6s %6s %6s %6s %6s %6s %6s" % (
    "song", "kind", "stars", "notes", "rows/bar", "run_l", "run_r", "dens_sd", "jack"))
for r in records:
    print("%-18s %-12s %6.2f %6d %6.2f %6.1f %6.1f %6.2f %6.3f" % (
        r["song"], r["kind"], r["stars"], r["notes"], r["rows_per_bar"],
        r["run_l"], r["run_r"], r["density_sd"], r["jack"]))

print()
for kind in sorted({r["kind"] for r in records}):
    group = [r for r in records if r["kind"] == kind]
    print("%-12s n=%2d  stars %.2f  notes %.0f  run_l %.1f  run_r %.1f  "
          "max_hand %.1f  dens_sd %.2f  jack %.3f" % (
              kind, len(group),
              sum(r["stars"] for r in group) / len(group),
              sum(r["notes"] for r in group) / len(group),
              sum(r["run_l"] for r in group) / len(group),
              sum(r["run_r"] for r in group) / len(group),
              max(max(r["run_l"], r["run_r"]) for r in group),
              sum(r["density_sd"] for r in group) / len(group),
              sum(r["jack"] for r in group) / len(group)))

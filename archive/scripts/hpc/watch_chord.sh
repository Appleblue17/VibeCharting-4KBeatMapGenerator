#!/bin/bash
# Watcher for HPC job 13003600 (chord-count moment-loss arm).
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOB=13003600
for i in $(seq 1 400); do
  out=$(scripts/hpc/ssh.sh "sacct -j $JOB -P -n -o State | head -1" 2>/dev/null)
  state=$(printf '%s\n' "$out" | head -1 | tr -d '[:space:]')
  echo "$(date -Is) iter=$i state=${state:-<none>}"
  case "$state" in
    RUNNING|PENDING|COMPLETING|CONFIGURING|"") ;;
    *) echo "JOB_FINISHED $state"; break;;
  esac
  sleep 120
done
echo "=== pulling artifacts ==="
sleep 45
mkdir -p data/hpc/chord_logs data/vc4k/osz_dbg_chord
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/dbg_chord_13003600.out" data/hpc/chord_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/dbg_chord.log.jsonl" data/vc4k/out/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k_test/osz_dbg_chord/" data/vc4k/osz_dbg_chord/ 2>&1 | tail -1
echo "=== osz pulled ==="
ls data/vc4k/osz_dbg_chord/ 2>/dev/null
echo "WATCH_DONE"

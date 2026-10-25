#!/bin/bash
# Watcher for HPC job 13004051 (tail-only arm, 2000 steps from 15k).
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOB=13004051
for i in $(seq 1 1400); do
  out=$(scripts/hpc/ssh.sh "sacct -j $JOB -P -n -o State | head -1" 2>/dev/null)
  state=$(printf '%s\n' "$out" | head -1 | tr -d '[:space:]')
  echo "$(date -Is) iter=$i state=${state:-<none>}"
  case "$state" in RUNNING|PENDING|COMPLETING|CONFIGURING|"") ;; *) echo "JOB_FINISHED $state"; break;; esac
  sleep 120
done
sleep 45
mkdir -p data/hpc/losses_logs data/vc4k/out data/vc4k/osz_tail15
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/dbg_tail_13004051.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/dbg_tail15.log.jsonl" data/vc4k/out/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k_test/osz_tail15/" data/vc4k/osz_tail15/ 2>&1 | tail -1
echo "WATCH_DONE"

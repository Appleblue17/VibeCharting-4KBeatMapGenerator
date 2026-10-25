#!/bin/bash
# Watcher for the corrected 600-step full-data tail arm 13006635.
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOB=13006635
for i in $(seq 1 900); do
  s=$(scripts/hpc/ssh.sh "sacct -j $JOB -P -n -o State | head -1" 2>/dev/null | head -1 | tr -d '[:space:]')
  echo "$(date -Is) iter=$i state=${s:-<none>}"
  case "$s" in RUNNING|PENDING|COMPLETING|CONFIGURING|"") ;; *) echo "JOB_FINISHED $s"; break;; esac
  sleep 120
done
sleep 45
mkdir -p data/hpc/losses_logs data/vc4k/out data/vc4k/osz_tail600full
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/tail600full_13006635.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/dbg_tail600full.log.jsonl" data/vc4k/out/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k_test/osz_tail600full/" data/vc4k/osz_tail600full/ 2>&1 | tail -1
echo "WATCH_DONE"

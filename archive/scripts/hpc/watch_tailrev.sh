#!/bin/bash
# Watcher for the tail600 review generation 13004048 (T=1.0) and 13004049 (T=0.5).
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOBS="13004048 13004049"
for i in $(seq 1 40); do
  states=""
  for j in $JOBS; do
    s=$(scripts/hpc/ssh.sh "sacct -j $j -P -n -o State | head -1" 2>/dev/null | head -1 | tr -d '[:space:]')
    states="$states $j=$s"
  done
  echo "$(date -Is) iter=$i$states"
  done_all=1
  for pair in $states; do
    case "${pair#*=}" in RUNNING|PENDING|COMPLETING|CONFIGURING|"") done_all=0;; esac
  done
  [ "$done_all" = 1 ] && { echo "ALL_FINISHED"; break; }
  sleep 60
done
sleep 15
mkdir -p data/hpc/losses_logs data/vc4k/osz_tail600
for j in $JOBS; do scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/tail_rev_$j.out" data/hpc/losses_logs/ 2>&1 | tail -1; done
scripts/hpc/rsync.sh "$TARGET:vc4k_test/osz_tail600/" data/vc4k/osz_tail600/ 2>&1 | tail -1
echo "=== osz ==="; ls data/vc4k/osz_tail600/ 2>/dev/null
echo "WATCH_DONE"

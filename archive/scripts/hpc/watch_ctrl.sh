#!/bin/bash
# Watcher for the controlled tail experiment: 13006966 (no-loss control) and 13006967 (its generation).
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOBS="13006966 13006967"
for i in $(seq 1 60); do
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
sleep 20
mkdir -p data/hpc/losses_logs
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/ctrl_train_13006966.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/ctrl_gen_13006967.out" data/hpc/losses_logs/ 2>&1 | tail -1
echo "WATCH_DONE"

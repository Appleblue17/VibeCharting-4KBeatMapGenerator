#!/bin/bash
# Watcher for tail continuation 13004092 and its dependent eval 13004093.
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOBS="13004092 13004093"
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
mkdir -p data/hpc/losses_logs data/vc4k/out
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/tail_cont_13004092.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/tail_eval2_13004093.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/tail1200_200552_475385_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
echo "WATCH_DONE"

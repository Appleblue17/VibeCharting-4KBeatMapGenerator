#!/bin/bash
# Watcher for the matrix runs (13031263-67) and the 30-chart evals (13031539 now, 13031540 matrix).
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOBS="13031263 13031264 13031265 13031266 13031267 13031651 13031652"
for i in $(seq 1 900); do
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
  sleep 120
done
sleep 45
mkdir -p data/hpc/losses_logs data/vc4k/out
for j in 13031263 13031264 13031265 13031266 13031267; do
  scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/ctrlsub_$j.out" data/hpc/losses_logs/ >/dev/null 2>&1 || true
done
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/evalglobs_13031651.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/evalglobs_13031652.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/ctrl*sub_s*_*_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
echo "WATCH_DONE"

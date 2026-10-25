#!/bin/bash
# Watcher for ctrl15full retry 13024780 and evals 13024781/13024782.
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOBS="13024780 13024781 13024782"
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
for j in 13024780 13024781 13024782; do
  scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/ctrlfull_13014005.out" /dev/null >/dev/null 2>&1 || true
done
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/ctrlfull_$JOB.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/ctrlfull_13024780.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/cevalall_13024781.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/cevalall_13024782.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/ctrl15full_*_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/ctrl21full_*_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
echo "WATCH_DONE"

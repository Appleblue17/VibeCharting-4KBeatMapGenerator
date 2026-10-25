#!/bin/bash
# Watcher for the twin full-data no-loss fine-tunes 13014005 (15k) / 13014006 (21k) and eval 13014007.
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOBS="13014005 13014006 13014007"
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
for j in 13014005 13014006 13014007; do
  scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/ctrlfull_$j.out" data/hpc/losses_logs/ 2>&1 | tail -1
done
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/ctrlfull_eval_13014007.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/ctrl15full_*_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/ctrl21full_*_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
echo "WATCH_DONE"

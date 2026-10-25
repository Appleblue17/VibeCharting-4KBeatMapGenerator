#!/bin/bash
# Watcher for the matched debug arms 13003794 (tail) and 13003795 (jack).
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOBS="13003794 13003795"
for i in $(seq 1 40); do
  states=""
  for j in $JOBS; do
    s=$(scripts/hpc/ssh.sh "sacct -j $j -P -n -o State | head -1" 2>/dev/null | head -1 | tr -d '[:space:]')
    states="$states $j=$s"
  done
  echo "$(date -Is) iter=$i$states"
  done_all=1
  for pair in $states; do
    case "${pair#*=}" in
      RUNNING|PENDING|COMPLETING|CONFIGURING|"") done_all=0;;
    esac
  done
  [ "$done_all" = 1 ] && { echo "ALL_FINISHED"; break; }
  sleep 60
done
sleep 20
mkdir -p data/hpc/losses_logs data/vc4k/out
for j in $JOBS; do
  scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/dbg_arm_$j.out" data/hpc/losses_logs/ 2>&1 | tail -1
done
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/tail_dbg_200552_475385_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/jack_dbg_200552_475385_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
echo "WATCH_DONE"

#!/bin/bash
# Watcher for the soft-tail arm 13004333 (tail_weight 0.5).
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOB=13004333
for i in $(seq 1 40); do
  s=$(scripts/hpc/ssh.sh "sacct -j $JOB -P -n -o State | head -1" 2>/dev/null | head -1 | tr -d '[:space:]')
  echo "$(date -Is) iter=$i state=${s:-<none>}"
  case "$s" in RUNNING|PENDING|COMPLETING|CONFIGURING|"") ;; *) echo "JOB_FINISHED $s"; break;; esac
  sleep 60
done
sleep 15
mkdir -p data/hpc/losses_logs data/vc4k/out
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/tail05_13004333.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/tail05_1412241_2911240_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
echo "WATCH_DONE"

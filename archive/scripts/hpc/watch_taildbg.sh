#!/bin/bash
# Watcher for the 30-min debug tail-loss test 13003659.
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOB=13003659
for i in $(seq 1 40); do
  out=$(scripts/hpc/ssh.sh "sacct -j $JOB -P -n -o State | head -1" 2>/dev/null)
  state=$(printf '%s\n' "$out" | head -1 | tr -d '[:space:]')
  echo "$(date -Is) iter=$i state=${state:-<none>}"
  case "$state" in
    RUNNING|PENDING|COMPLETING|CONFIGURING|"") ;;
    *) echo "JOB_FINISHED $state"; break;;
  esac
  sleep 60
done
sleep 20
mkdir -p data/hpc/losses_logs data/vc4k/out
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/tail_dbg_13003659.out" data/hpc/losses_logs/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/dbg_tail_dbg.log.jsonl" data/vc4k/out/ 2>&1 | tail -1
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/tail_dbg_200552_T1.0.osu" data/vc4k/out/ 2>&1 | tail -1
echo "WATCH_DONE"

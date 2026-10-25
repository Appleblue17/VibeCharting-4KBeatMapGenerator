#!/bin/bash
# Wait for the guard verification Slurm job, then print its result. Prints a final summary line.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
JOB=13042640
LOG=/hpc2hdd/home/dsaa2012_056/vc4k_test/logs
for i in $(seq 1 240); do
  state=$("$REPO/scripts/hpc/ssh.sh" "squeue -h -j $JOB -o %T 2>/dev/null" 2>/dev/null | tr -d '[:space:]')
  if [ -z "$state" ]; then
    echo "job $JOB left the queue after $i checks"
    break
  fi
  echo "check $i: $state"
  sleep 60
done
"$REPO/scripts/hpc/ssh.sh" "sacct -j $JOB --format=JobID,State,Elapsed,ExitCode 2>/dev/null | head -4; echo '=== STDOUT ==='; cat $LOG/guard_${JOB}.out 2>/dev/null; echo '=== STDERR (warnings) ==='; cat $LOG/guard_${JOB}.err 2>/dev/null" 2>/dev/null
echo "WATCHER_DONE"

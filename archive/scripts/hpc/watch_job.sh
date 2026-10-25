#!/bin/bash
# Wait for a Slurm job, then print its stdout and the tail of its stderr.
# Usage: watch_job.sh <jobid> <log-prefix>
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
JOB=$1
PREFIX=$2
LOG=/hpc2hdd/home/dsaa2012_056/vc4k_test/logs
for i in $(seq 1 360); do
  state=$("$REPO/scripts/hpc/ssh.sh" "squeue -h -j $JOB -o %T 2>/dev/null" 2>/dev/null | tr -d '[:space:]')
  if [ -z "$state" ]; then
    echo "job $JOB left the queue after $i checks"
    break
  fi
  echo "check $i: $state"
  sleep 60
done
"$REPO/scripts/hpc/ssh.sh" "sacct -j $JOB --format=JobID,State,Elapsed,ExitCode 2>/dev/null | head -4; echo '=== STDOUT ==='; cat $LOG/${PREFIX}_${JOB}.out 2>/dev/null; echo '=== STDERR tail ==='; tail -40 $LOG/${PREFIX}_${JOB}.err 2>/dev/null" 2>/dev/null
echo "WATCHER_DONE"

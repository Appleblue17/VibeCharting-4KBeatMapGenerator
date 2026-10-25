#!/bin/bash
# Watcher for HPC job 13000988 (formal4 continuation to 21000 steps).
# Polls Slurm; on completion pulls the run log and generated charts locally, then exits.
set -uo pipefail
cd "$(dirname "$0")/../.."
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' .secret)
JOB=13000988
for i in $(seq 1 400); do
  out=$(scripts/hpc/ssh.sh "sacct -j $JOB -P -n -o State | head -1" 2>/dev/null)
  state=$(printf '%s\n' "$out" | head -1 | tr -d '[:space:]')
  echo "$(date -Is) iter=$i state=${state:-<none>}"
  case "$state" in
    RUNNING|PENDING|COMPLETING|CONFIGURING|"") ;;
    *) echo "JOB_FINISHED $state"; break;;
  esac
  sleep 120
done
echo "=== pulling artifacts ==="
sleep 45
mkdir -p data/hpc/21k_logs data/vc4k/osz_formal4_21k
scripts/hpc/rsync.sh "$TARGET:vc4k_test/logs/formal4cont_13000988.out" data/hpc/21k_logs/ 2>&1 | tail -2
scripts/hpc/rsync.sh "$TARGET:vc4k/repo/data/vc4k/out/formal4.log.jsonl" data/vc4k/out/ 2>&1 | tail -2
scripts/hpc/rsync.sh "$TARGET:vc4k_test/osz_formal4_21k/" data/vc4k/osz_formal4_21k/ 2>&1 | tail -3
echo "=== osz pulled ==="
ls -la data/vc4k/osz_formal4_21k/ 2>/dev/null
echo "WATCH_DONE"

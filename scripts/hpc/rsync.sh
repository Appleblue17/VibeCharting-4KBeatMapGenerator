#!/bin/bash
# rsync to/from the HPC cluster with the same key/config as ssh.sh.
# Remote specs use the target from .secret, e.g.
#   scripts/hpc/rsync.sh data/vc4k/samples/ dsaa2012_056@hpc2login.hpc.hkust-gz.edu.cn:vc4k/data/
#   scripts/hpc/rsync.sh dsaa2012_056@hpc2login.hpc.hkust-gz.edu.cn:vc4k/out/ data/vc4k/hpc_out/
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
KEY="$REPO/data/hpc/id_ed25519"
KNOWN="$REPO/data/hpc/known_hosts"
[ -f "$KEY" ] || { echo "missing $KEY; set up key auth first" >&2; exit 1; }
RSH="ssh -F /dev/null -o UserKnownHostsFile=$KNOWN -o StrictHostKeyChecking=accept-new -o IdentitiesOnly=yes -o BatchMode=yes -i $KEY"
exec rsync -az --info=progress2 -e "$RSH" "$@"

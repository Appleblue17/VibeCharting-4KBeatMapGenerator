#!/bin/bash
# Run a command on the HPC login node in a login shell (Slurm lives in /opt/slurm/bin).
#
# Credentials come from the git-ignored .secret in the repo root:
#   ssh: user@host
#   password: ...
# The command is read from stdin (or the arguments) and base64-encoded so quotes, %, $ and
# the heredocs inside it cannot be expanded locally or mangled by ssh.
#
# Usage:  scripts/hpc/ssh.sh 'sinfo -s'
#         cat job.sh | scripts/hpc/ssh.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SECRET="$REPO/.secret"
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' "$SECRET")
[ -n "$TARGET" ] || { echo "no 'ssh:' entry in $SECRET" >&2; exit 1; }
askpass=$(mktemp)
trap 'rm -f "$askpass"' EXIT
printf '#!/bin/bash\nsed -n '\''s/^password[:=][[:space:]]*//p'\'' %q\n' "$SECRET" > "$askpass"
chmod 700 "$askpass"
known="$REPO/data/hpc/known_hosts"
mkdir -p "$(dirname "$known")"
if [ $# -gt 0 ]; then cmd="$*"; else cmd="$(cat)"; fi
[ -n "$cmd" ] && cmd="$cmd" || cmd=hostname
b64=$(printf '%s' "$cmd" | base64 -w0)
env SSH_ASKPASS="$askpass" SSH_ASKPASS_REQUIRE=force DISPLAY=:0 \
  ssh -F /dev/null -o UserKnownHostsFile="$known" -o StrictHostKeyChecking=accept-new \
    -o PreferredAuthentications=password -o PubkeyAuthentication=no \
    -o NumberOfPasswordPrompts=1 -o ConnectTimeout=25 \
    "$TARGET" "echo $b64 | base64 -d | bash -l"

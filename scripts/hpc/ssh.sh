#!/bin/bash
# Run a command on the HPC login node in a login shell (Slurm lives in /opt/slurm/bin).
#
# Auth prefers the key at data/hpc/id_ed25519 and falls back to the password in the git-ignored
# .secret (ssh:/password: lines) when the key is absent. The command is read from stdin (or the
# arguments) and base64-encoded so quotes, %, $ and heredocs survive.
#
# Usage:  scripts/hpc/ssh.sh 'sinfo -s'
#         cat job.sh | scripts/hpc/ssh.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SECRET="$REPO/.secret"
KEY="$REPO/data/hpc/id_ed25519"
KNOWN="$REPO/data/hpc/known_hosts"
TARGET=$(sed -n 's/^ssh[:=][[:space:]]*//p' "$SECRET")
[ -n "$TARGET" ] || { echo "no 'ssh:' entry in $SECRET" >&2; exit 1; }
mkdir -p "$(dirname "$KNOWN")"
if [ $# -gt 0 ]; then cmd="$*"; else cmd="$(cat)"; fi
[ -n "$cmd" ] || cmd=hostname
b64=$(printf '%s' "$cmd" | base64 -w0)
remote="echo $b64 | base64 -d | bash -l"
common=(-F /dev/null -o UserKnownHostsFile="$KNOWN" -o StrictHostKeyChecking=accept-new
        -o ConnectTimeout=25)
if [ -f "$KEY" ]; then
  exec ssh "${common[@]}" -i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes "$TARGET" "$remote"
fi
askpass=$(mktemp)
trap 'rm -f "$askpass"' EXIT
printf '#!/bin/bash\nsed -n '\''s/^password[:=][[:space:]]*//p'\'' %q\n' "$SECRET" > "$askpass"
chmod 700 "$askpass"
env SSH_ASKPASS="$askpass" SSH_ASKPASS_REQUIRE=force DISPLAY=:0 \
  ssh "${common[@]}" -o PreferredAuthentications=password -o PubkeyAuthentication=no \
      -o NumberOfPasswordPrompts=1 "$TARGET" "$remote"

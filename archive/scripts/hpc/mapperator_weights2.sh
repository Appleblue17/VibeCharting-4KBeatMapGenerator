#!/bin/bash
# Prefetch only the Whisper backbone config files that VarWhisperConfig.from_pretrained reads.
set -u
LOG=$HOME/mapperatorinator_weights2.log
exec > "$LOG" 2>&1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
cd "$HOME/mapperatorinator"
source .venv/bin/activate
python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("openai/whisper-small", "OliBomby/varwhisper-small"):
    print("downloading", repo, flush=True)
    print(snapshot_download(repo, allow_patterns=["*.json", "*.txt"]))
PY
echo "WEIGHTS2_DONE $(date)"

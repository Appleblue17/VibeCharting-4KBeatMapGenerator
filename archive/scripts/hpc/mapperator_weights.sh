#!/bin/bash
# Prefetch the Mapperatorinator V32 weights and the osu-diffusion checkpoint via the HF mirror.
set -eu
export HF_ENDPOINT=https://hf-mirror.com
cd "$HOME/mapperatorinator"
source .venv/bin/activate
python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("OliBomby/Mapperatorinator-v32", "OliBomby/osu-diffusion-v2"):
    print("downloading", repo, flush=True)
    print(snapshot_download(repo, allow_patterns=None))
PY
echo "WEIGHTS_DONE"

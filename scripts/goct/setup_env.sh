#!/usr/bin/env bash
# Build a GOCT-ONLY virtualenv (Stage 0 reproduction).
#
# Kept separate from the project's own environment: GOCT is a reproduction target,
# so its dependency pins must not constrain the environment we later build for our
# own model. Nothing here modifies the system Python.
#
# Usage:
#   bash scripts/goct/setup_env.sh
#   source .venv-goct/bin/activate
set -euo pipefail

cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv-goct}"

echo "==> interpreter: $($PYTHON --version) ($(command -v $PYTHON))"
if [ ! -d "$VENV" ]; then
  "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
. "$VENV/bin/activate"

python -m pip install --upgrade pip wheel

echo "==> installing PyPI dependencies"
pip install \
  "numpy>=2" "scipy" "h5py" "soundfile" "librosa" \
  "hydra-core" "omegaconf" "tqdm" "gdown" "pytest"

echo "==> installing CPU-only PyTorch"
# The '==2.9.1+cpu' pin matters: --extra-index-url exposes PyPI so torch's own
# dependencies resolve, but PyPI also has a (CUDA) torch 2.14.0 that pip would
# otherwise prefer. The '+cpu' local version exists only on the CPU index.
pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  "torch==2.9.1+cpu"

python - <<'PY'
import torch, numpy, scipy, h5py, soundfile, librosa
print("torch    ", torch.__version__, "| cuda:", torch.cuda.is_available())
print("numpy    ", numpy.__version__)
print("scipy    ", scipy.__version__)
print("h5py     ", h5py.__version__)
print("soundfile", soundfile.__version__)
print("librosa  ", librosa.__version__)
PY

echo
echo "Done. Activate with:  source $VENV/bin/activate"

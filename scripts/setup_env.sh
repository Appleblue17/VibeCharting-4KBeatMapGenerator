#!/usr/bin/env bash
# Build the project's own virtualenv (CPU dev default).
#
# Kept separate from the Stage 0 GOCT environment (goct/setup_env.sh): GOCT is a
# reproduction target, so its older pins must not constrain our project.
# Nothing here modifies the system Python.
#
# Usage:
#   bash scripts/setup_env.sh
#   source .venv/bin/activate
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"
TORCH_VERSION="${TORCH_VERSION:-2.9.1+cpu}"

echo "==> interpreter: $($PYTHON --version) ($(command -v $PYTHON))"
if [ ! -d "$VENV" ]; then
  "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
. "$VENV/bin/activate"

python -m pip install --upgrade pip wheel

echo "==> installing PyPI dependencies"
pip install "numpy>=2" "scipy" "soundfile" "librosa" "pytest"

echo "==> installing CPU-only PyTorch ($TORCH_VERSION)"
# The explicit +cpu pin matters: --extra-index-url exposes PyPI so torch dependencies
# resolve, but PyPI also ships a CUDA build that pip would otherwise prefer.
pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  "torch==$TORCH_VERSION"

python - <<'PY'
import torch, numpy, scipy, soundfile
try:
    import librosa
    print("librosa  ", librosa.__version__)
except Exception as error:  # noqa: BLE001
    print("librosa import failed:", error)
print("torch    ", torch.__version__, "| cuda:", torch.cuda.is_available())
print("numpy    ", numpy.__version__)
print("scipy    ", scipy.__version__)
print("soundfile", soundfile.__version__)
PY

echo
echo "Done. Activate with:  source $VENV/bin/activate"

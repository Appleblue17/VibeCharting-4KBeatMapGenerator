#!/bin/bash
# One-time Mapperatorinator setup on the cluster login node.
# Separate venv so the training environment is untouched. Logs to $HOME/mapperatorinator_setup.log.
set -u
PY=/hpc2ssd/softwares/anaconda3/bin/python3.11
DIR=$HOME/mapperatorinator
LOG=$HOME/mapperatorinator_setup.log
exec > "$LOG" 2>&1
echo "start $(date)"
if [ ! -d "$DIR/.git" ]; then
  rm -rf "$DIR"
  git clone --depth 1 https://github.com/OliBomby/Mapperatorinator.git "$DIR"
fi
cd "$DIR"
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv
fi
source .venv/bin/activate
python -m pip install -U pip wheel setuptools
# PyTorch is not in requirements.txt; the README says install it separately. Default PyPI CUDA wheel.
pip install torch
# Skip the GUI (pywebview/pyqt) and training-only profilers; keep everything inference needs.
grep -v -E '^(pywebview|pyqtwebengine|flask|torch_tb_profiler|wandb)' requirements.txt > requirements-nogui.txt
pip install -r requirements-nogui.txt
python -c "import torch, hydra, transformers, nnAudio; print('OK torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
echo "DONE $(date)"

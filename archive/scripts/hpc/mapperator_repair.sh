#!/bin/bash
# Fix the Mapperatorinator venv for the cluster's CUDA 12.8 driver: graft the training venv's
# torch 2.14.1+cu126 stack over the cu130 install, and add wandb (osuT5 imports it at module load).
set -u
LOG=$HOME/mapperatorinator_repair.log
exec > "$LOG" 2>&1
echo "start $(date)"
SM=$HOME/mapperatorinator/.venv/lib/python3.11/site-packages
ST=$HOME/vc4k/.venv/lib/python3.11/site-packages
echo "removing cu130 torch stack"
rm -rf "$SM/torch" "$SM/torch-2.14.1.dist-info" "$SM/torchgen" "$SM/nvidia"
rm -rf "$SM"/nvidia_*.dist-info
echo "copying cu126 torch stack from the training venv"
cp -a "$ST/torch" "$SM/"
cp -a "$ST/torch-2.14.1+cu126.dist-info" "$SM/"
cp -a "$ST/torchgen" "$SM/"
cp -a "$ST/nvidia" "$SM/"
cp -a "$ST"/nvidia_*_cu12-*.dist-info "$SM/"
echo "installing wandb"
$HOME/mapperatorinator/.venv/bin/pip install wandb
echo "versions:"
$HOME/mapperatorinator/.venv/bin/python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)"
$HOME/mapperatorinator/.venv/bin/python -c "import wandb;print('wandb',wandb.__version__)"
echo "REPAIR_DONE $(date)"

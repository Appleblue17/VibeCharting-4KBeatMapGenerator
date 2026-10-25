#!/bin/bash
# Kernel A/B (A800 partition): 500 steps, same init, three configs on one node, reporting the
# trainer's cumulative step time and val loss. band16 new SDPA vs band32 new SDPA vs dense v2ctrl.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_ktime8
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ktime8_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ktime8_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for name in v2_16 v2_32 v2ctrl; do
  echo "================ $name ================"
  /usr/bin/time -f "$name WALL %e s" \
    python scripts/train_stage1.py --config "configs/timing_$name.toml" \
      --device cuda --out "data/vc4k/out/timing_$name.pt"
done
echo "================ done ================"

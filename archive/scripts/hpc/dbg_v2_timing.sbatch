#!/bin/bash
# Kernel A/B: same 500-step training, same init, three configs, one node. Reports the trainer's own
# cumulative step time and val loss. band16 new SDPA vs band32 new SDPA vs dense (v2ctrl, no window).
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/dbg_v2_timing.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_ktime
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ktime_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ktime_%j.err
#SBATCH -n 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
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

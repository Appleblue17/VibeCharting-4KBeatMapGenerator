#!/bin/bash
# Microbenchmark the v2 banded cross-attention kernel: current gather vs offset accumulation
# vs union-chunk SDPA vs the dense (v2ctrl) fused ceiling. Forward+backward, peak memory.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/bench_banded.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_bench
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/bench_banded_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/bench_banded_%j.err
#SBATCH -n 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for shape in tiny short long huge; do
  python scripts/bench_banded_cross.py --device cuda --shape "$shape" \
    --kernels gather,offsets,offsets_online,union,dense --warmup 2 --iters 5
done
echo "================ forward only ================"
for shape in long huge; do
  python scripts/bench_banded_cross.py --device cuda --shape "$shape" \
    --kernels gather,offsets,union,dense --warmup 2 --iters 5 --forward-only
done
echo "================ done ================"

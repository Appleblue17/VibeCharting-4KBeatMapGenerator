#!/bin/bash
# v4a.3 D1: teacher-forced expected counts vs human counts, 8 songs x 4 checkpoints.
#SBATCH -p debug
#SBATCH -J vc4k_count
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/count_probe_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/count_probe_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

SONGS="1677199_4399292,434405_937378,1386965_2864883,2163301_4562249,2170099_4579796,1557840_3182325,1984411_4121559,1359424_3618014"

python scripts/hpc/count_probe.py --arm v3 --ckpt data/vc4k/out/v3.pt --gen-root "$HOME/vc4k_test/v3" --gen-name v3.osu --songs "$SONGS" --device cuda
python scripts/hpc/count_probe.py --arm a0 --ckpt data/vc4k/out/v4a1_a0.pt --songs "$SONGS" --device cuda
python scripts/hpc/count_probe.py --arm a2a --ckpt data/vc4k/out/v4a2_a2a.pt --gen-root "$HOME/vc4k_test/v4a2/predicted" --gen-name pred.osu --songs "$SONGS" --device cuda
python scripts/hpc/count_probe.py --arm v4a --ckpt data/vc4k/out/v4a_plan.pt --gen-root "$HOME/vc4k_test/v4a" --gen-name v4a.osu --songs "$SONGS" --device cuda
echo "================ done ================"

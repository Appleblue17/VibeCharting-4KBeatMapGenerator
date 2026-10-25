#!/bin/bash
# v4a.5 diagnostic: teacher-forced counts of the DAgger checkpoint (local policy check).
#SBATCH -p debug
#SBATCH -J vc4k_dagtf
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dagger_tf_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dagger_tf_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
SONGS="1677199_4399292,434405_937378,1386965_2864883,2163301_4562249,2170099_4579796,1557840_3182325,1984411_4121559,1359424_3618014"
python scripts/hpc/count_probe.py --arm v4a5 --ckpt data/vc4k/out/v4a5_selfprefix.pt --songs "$SONGS" --device cuda
echo "================ done ================"

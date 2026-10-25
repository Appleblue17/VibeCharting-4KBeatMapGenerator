#!/bin/bash
# Cache the beat-aligned mel for every chart that lacks one, so the next run can use the full corpus
# (~16.4k charts) instead of the 9.6k already cached. Single process, ~2-3h for the remaining ~6.8k.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/cache_all.sbatch'
#SBATCH -p i64m512u
#SBATCH -J vc4k_cache
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/cache_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/cache_%j.err
#SBATCH -n 1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
python scripts/cache_mel.py --data data/vc4k/samples --cache data/vc4k/mel

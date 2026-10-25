#!/bin/bash
# Shoujo A density probe: generate at several difficulty targets and seeds, then print the osu!
# star rating of each output (rosu-pp-py from the Mapperatorinator venv).
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/shoujo_sweep.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_shoujo
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/shoujo_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/shoujo_%j.err
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/shoujo_sweep"; mkdir -p "$OUT"
OSU=$(ls data/vc4k/samples/1677199_4399292/*.osu)
for D in 5.62 7.0 8.0; do
  for S in 0 1 2; do
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/ft_f5_step001500.pt \
      --out "$OUT/d-$D-s$S.osu" --difficulty "$D" --temperature 1.0 --seed "$S" \
      --device cuda --max-hold-beats 32 2>&1 | tail -1
  done
done
echo "================ star ratings ================"
source "$HOME/mapperatorinator/.venv/bin/activate"
python scripts/hpc/star_rating.py "$OUT"/*.osu
python scripts/hpc/star_rating.py "$HOME/vc4k/repo/data/vc4k/samples/1677199_4399292"/*.osu
echo "================ done ================"

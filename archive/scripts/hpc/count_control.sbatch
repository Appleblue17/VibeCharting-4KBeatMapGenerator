#!/bin/bash
# v4a.3 D2 rerun: escal ating POS bias on two v4a failure songs, then star audit b0 vs matched.
#SBATCH -p debug
#SBATCH -J vc4k_d2
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/count_control_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/count_control_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/v4a3_d2b"
rm -rf "$OUT"; mkdir -p "$OUT"
SONGS="1677199_4399292,434405_937378"
SONGS_AUDIT=$(echo "$SONGS" | tr "," " ")
python scripts/hpc/count_control.py --ckpt data/vc4k/out/v4a_plan.pt --songs "$SONGS" --out-root "$OUT" --device cuda

echo "================ stars: bias 0 ================"
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/audit_compare.py --ours-root "$OUT/b0" --ours-name pred.osu --base-root "$HOME/vc4k_test/v3" --songs "$SONGS_AUDIT" 2>&1
echo "================ stars: count-matched ================"
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/audit_compare.py --ours-root "$OUT/final" --ours-name pred.osu --base-root "$HOME/vc4k_test/v3" --songs "$SONGS_AUDIT" 2>&1
echo "================ done ================"

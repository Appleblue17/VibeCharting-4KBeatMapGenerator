#!/bin/bash
# Shoujo A: reproduce d=5.618, then d=6.0 and d=7.0, packed into one .osz (A800 copy).
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/shoutest_a800.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_shou
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/shou_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/shou_%j.err
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
SAMPLE="$HOME/vc4k/repo/data/vc4k/samples/1677199_4399292"
OSU=$(ls "$SAMPLE"/*.osu | head -1)
OUT="$HOME/vc4k_test/shoutest"; mkdir -p "$OUT"
CKPT=data/vc4k/out/ft_f5_step001500.pt

echo "=== d 5.61801 (reproduce) ==="
python scripts/generate.py --osu "$OSU" --ckpt "$CKPT" --out "$OUT/d561.osu" \
  --difficulty 5.61801 --temperature 1.0 --seed 0 --device cuda --version "d5.61"
echo "=== d 6.0 ==="
python scripts/generate.py --osu "$OSU" --ckpt "$CKPT" --out "$OUT/d600.osu" \
  --difficulty 6.0 --temperature 1.0 --seed 0 --device cuda --version "d6.00"
echo "=== d 7.0 ==="
python scripts/generate.py --osu "$OSU" --ckpt "$CKPT" --out "$OUT/d700.osu" \
  --difficulty 7.0 --temperature 1.0 --seed 0 --device cuda --version "d7.00"

echo "=== hitobject lines ==="
for f in d561 d600 d700; do printf "%s " "$f"; grep -c "^[0-9]" "$OUT/$f.osu"; done

echo "=== pack ==="
python scripts/hpc/pack_charts.py "$SAMPLE" "$OUT/Shoujo_A_d561_d6_d7.osz" \
  "d5.61=$OUT/d561.osu" "d6.00=$OUT/d600.osu" "d7.00=$OUT/d700.osu"
ls -l "$OUT"
echo "================ done ================"

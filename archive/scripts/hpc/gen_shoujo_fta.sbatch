#!/bin/bash
# Shoujo A from arm A (ft_v3_step001500) at the dataset difficulty and at d=5 and d=4, plus the
# same hand/density metrics. The v2 model failed this song (3.56 stars, hold-heavy at target d).
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/gen_shoujo_fta.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_shoujofta
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/shoujofta_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/shoujofta_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/shoujo_ftA"
rm -rf "$OUT"; mkdir -p "$OUT/1677199_4399292"
OSU=$(ls data/vc4k/samples/1677199_4399292/*.osu | head -1)

for D in 5.62 5.0 4.0; do
  echo "== Shoujo A d=$D =="
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/ft_v3_step001500.pt \
    --out "$OUT/1677199_4399292/d$D.osu" --difficulty "$D" --temperature 1.0 --seed 0 \
    --device cuda --max-hold-beats 32 --version "ftA d$D" --osz-dir "$OUT/1677199_4399292" \
    2>&1 | tail -1
  mv -f "$OUT/1677199_4399292/1677199_4399292.osz" "$OUT/1677199_4399292/Shoujo_A_d$D.osz" 2>/dev/null
done

echo "================ metrics ================"
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/v3_probe.py "$OUT"
ls -la "$OUT/1677199_4399292"
echo "================ done ================"

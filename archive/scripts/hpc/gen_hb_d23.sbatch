#!/bin/bash
# Heavenly Blast (2022 Remaster) at d=2 and d=3 with ft1500, T=1.0, seed 0.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/gen_hb_d23.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_hbd23
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/hbd23_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/hbd23_%j.err
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_requests"; mkdir -p "$OUT"
CKPT=data/vc4k/out/ft_f5_step001500.pt

echo "=========== Heavenly Blast d2 ==========="
python scripts/generate.py --osu "$HOME/vc4k/requests/hb/src/source.osu" \
  --ckpt "$CKPT" --out "$OUT/Heavenly_Blast_2022_Remaster_d2.osu" \
  --difficulty 2.0 --temperature 1.0 --version "ft1500 T1.0 d2" --seed 0 \
  --device cuda --osz-dir "$OUT"
mv -f "$OUT/src.osz" "$OUT/Heavenly_Blast_2022_Remaster_d2.osz"

echo "=========== Heavenly Blast d3 ==========="
python scripts/generate.py --osu "$HOME/vc4k/requests/hb/src/source.osu" \
  --ckpt "$CKPT" --out "$OUT/Heavenly_Blast_2022_Remaster_d3.osu" \
  --difficulty 3.0 --temperature 1.0 --version "ft1500 T1.0 d3" --seed 0 \
  --device cuda --osz-dir "$OUT"
mv -f "$OUT/src.osz" "$OUT/Heavenly_Blast_2022_Remaster_d3.osz"

echo "=== produced ==="; ls -la "$OUT"/Heavenly_Blast_2022_Remaster_d*.osz
echo "================ done ================"

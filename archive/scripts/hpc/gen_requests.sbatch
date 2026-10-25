#!/bin/bash
# Generate the three user-requested songs with ft1500 at T=1.0 (d=3/4/5), tagging each chart's
# difficulty name. Digibuprofen and Destroy come from the local corpus; Heavenly Blast (2022 Remaster)
# was fetched from osu! and its 4K-mania source is synthesized from the remaster's timing points.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/gen_requests.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_genreq
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/genreq_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/genreq_%j.err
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

echo "=========== Digibuprofen @ d3 ==========="
python scripts/generate.py --osu data/vc4k/samples/1941403_4143697/4143697.osu \
  --ckpt "$CKPT" --out "$OUT/Digibuprofen_d3.osu" --difficulty 3.0 --temperature 1.0 \
  --version "ft1500 T1.0 d3" --seed 0 --device cuda --osz-dir "$OUT"
mv -f "$OUT/1941403_4143697.osz" "$OUT/Digibuprofen_d3.osz"

echo "=========== Destroy, Destroy, Destroy The Happy End @ d5 ==========="
python scripts/generate.py --osu data/vc4k/samples/1769310_4423768/4423768.osu \
  --ckpt "$CKPT" --out "$OUT/Destroy_Destroy_Destroy_d5.osu" --difficulty 5.0 --temperature 1.0 \
  --version "ft1500 T1.0 d5" --seed 0 --device cuda --osz-dir "$OUT"
mv -f "$OUT/1769310_4423768.osz" "$OUT/Destroy_Destroy_Destroy_d5.osz"

echo "=========== Heavenly Blast (2022 Remaster) @ d4 ==========="
python scripts/generate.py --osu "$HOME/vc4k/requests/hb/src/source.osu" \
  --ckpt "$CKPT" --out "$OUT/Heavenly_Blast_2022_Remaster_d4.osu" --difficulty 4.0 --temperature 1.0 \
  --version "ft1500 T1.0 d4" --seed 0 --device cuda --osz-dir "$OUT"
mv -f "$OUT/src.osz" "$OUT/Heavenly_Blast_2022_Remaster_d4.osz"

echo "=== produced ==="; ls -la "$OUT"/*.osz
echo "================ done ================"

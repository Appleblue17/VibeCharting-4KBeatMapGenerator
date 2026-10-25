#!/bin/bash
# Second blind round. Four songs at different difficulties, ours = arm A step 1500. Each .osz holds
# the three charts as randomized A/B/C with the creator/IDs/labels stripped.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/make_blind_v3.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_blind3
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/blind3_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/blind3_%j.err
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

OUT="$HOME/vc4k_test/blind_v3"
rm -rf "$OUT"; mkdir -p "$OUT"

# Noi! 1.14 | Heat abnormal 2.50 | Tenkai Rising 4.24 | Shoujo A 5.62 (seed 1: the seed-0
# chart was already playtested unblinded). 272785 was dropped: Mapperatorinator produced no chart.
for spec in "587439_1243935:1.14:0" "2347454_5109529:2.50:0" \
            "642016_1361219:4.24:0" "1677199_4399292:5.62:1"; do
  F=$(echo "$spec" | cut -d: -f1); D=$(echo "$spec" | cut -d: -f2); SEED=$(echo "$spec" | cut -d: -f3)
  mkdir -p "$OUT/$F/ours"
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  echo "== $F d=$D seed=$SEED =="
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/ft_v3_step001500.pt \
    --out "$OUT/$F/ours/v3.osu" --difficulty "$D" --temperature 1.0 --seed "$SEED" \
    --device cuda --max-hold-beats 32 --version "v3 d$D" 2>&1 | tail -1
done

echo "================ bundle ================"
PYTHONPATH="$HOME/vc4k/repo/src" python scripts/hpc/make_blind.py \
  --out "$OUT" --ours-root "$OUT" --ours-name v3.osu \
  --song "587439_1243935:Noi" \
  --song "2347454_5109529:Heat_Abnormal" \
  --song "642016_1361219:Tenkai_Rising" \
  --song "1677199_4399292:Shoujo_A"
ls -la "$OUT"/*.osz
echo "================ done ================"

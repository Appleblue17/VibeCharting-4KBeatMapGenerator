#!/bin/bash
# Fine-tune formal5 (v2, cross_band=32, joint) for 3000 steps at lr 1e-4, keeping every 500-step
# checkpoint, then generate the same four songs from each snapshot to see whether (and when) the
# pair-alternation loop is resolved. Also measures pooled style metrics against human/formal4/formal5.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/ft_v2.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_ft
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ft_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ft_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L

echo "=========== fine-tune formal5 (snapshot every 500) ==========="
python scripts/train_stage1.py --config configs/ft_f5.toml --device cuda
echo "=== checkpoints ==="; ls -la data/vc4k/out/ft_f5*.pt

echo "=========== generate from each snapshot ==========="
OUT="$HOME/vc4k_test/osz_ft"; mkdir -p "$OUT"
SNAPS="ft_f5_step000500 ft_f5_step001000 ft_f5_step001500 ft_f5_step002000 ft_f5_step002500 ft_f5_step003000"
for M in $SNAPS; do
  for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385; do
    OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
    D=$(python -c "import json;print(json.load(open('data/vc4k/samples/$F/meta.json'))['difficultyrating'])" 2>/dev/null || echo 5.0)
    for T in 1.0 0.7; do
      NAME="$M-$F-d$D-T$T"
      python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/$M.pt \
        --out "$OUT/$NAME.osu" --difficulty "$D" --temperature "$T" --seed 0 \
        --device cuda --osz-dir "$OUT"
      mv "$OUT/$F.osz" "$OUT/$NAME.osz"
    done
  done
done

echo "=========== pooled run metrics (T=1.0 snapshots) ==========="
python scripts/run_metrics.py \
  human='data/vc4k/samples/*/*.osu' \
  "formal5_T1=$HOME/vc4k_test/osz_cmp45/formal5-*-T1.0.osu" \
  "formal4_T1=$HOME/vc4k_test/osz_cmp45/formal4-*-T1.0.osu" \
  "ft_s0500=$OUT/ft_f5_step000500-*-T1.0.osu" \
  "ft_s1000=$OUT/ft_f5_step001000-*-T1.0.osu" \
  "ft_s1500=$OUT/ft_f5_step001500-*-T1.0.osu" \
  "ft_s2000=$OUT/ft_f5_step002000-*-T1.0.osu" \
  "ft_s2500=$OUT/ft_f5_step002500-*-T1.0.osu" \
  "ft_s3000=$OUT/ft_f5_step003000-*-T1.0.osu" \
  "ft_s3000_T07=$OUT/ft_f5_step003000-*-T0.7.osu"

echo "=========== own-prefix sharpness, first and last snapshot ==========="
python scripts/probe_generated_prefix.py ft_s0500=data/vc4k/out/ft_f5_step000500.pt \
  --song 1412241_2911240 --chart "$OUT/ft_f5_step000500-1412241_2911240-*.osu" \
  --device cuda --temperatures 0.7,1.0,1.6
python scripts/probe_generated_prefix.py ft_s3000=data/vc4k/out/ft_f5_step003000.pt \
  --song 1412241_2911240 --chart "$OUT/ft_f5_step003000-1412241_2911240-*.osu" \
  --device cuda --temperatures 0.7,1.0,1.6
echo "================ done ================"

#!/bin/bash
# Evaluate ft_f5_step001500 (the val and style minimum) against ft3000 and formal5:
#   * diagnose_stage1: teacher-forced + free-running event/onset F1 on the same val split as compare45;
#   * audio_alignment_report: does the fine-tune still follow the music;
#   * style on 8 held-out songs at T=1.0/1.3 (tighter than the 4-song snapshot table).
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/ft_eval.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_fteval
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/fteval_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/fteval_%j.err
#SBATCH -n 8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
COMMON="--data data/vc4k/samples --cache data/vc4k/mel --cached-only --top-n 10000 --rank-by playcount --limit 10000 --seed 0 --max-enc-tokens 16000 --stem-strides 1,2,2,2 --device cuda"

echo "=========== diagnose ft1500 (full sweep, matches compare45) ==========="
python scripts/diagnose_stage1.py --out data/vc4k/out/ft_f5_step001500.pt $COMMON \
  --examples 8 --split val --temperature-sweep 0,1.0 --difficulty-sweep 1,3,5,7
echo "=========== diagnose ft3000 ==========="
python scripts/diagnose_stage1.py --out data/vc4k/out/ft_f5_step003000.pt $COMMON \
  --examples 8 --split val --temperature-sweep 0,1.0

echo "=========== audio alignment ==========="
python scripts/audio_alignment_report.py \
  ft1500=data/vc4k/out/ft_f5_step001500.pt \
  ft3000=data/vc4k/out/ft_f5_step003000.pt \
  formal5=data/vc4k/out/formal5.pt \
  --charts 8 --limit 10000 --seed 0 --top-n 10000 --rank-by playcount \
  --temperature 1.0 --device cuda --swap

echo "=========== style: 8 held-out songs, ft1500 T=1.0/1.3 ==========="
OUT="$HOME/vc4k_test/osz_fteval"; mkdir -p "$OUT"
FOLDERS=$(python -c "import sys; sys.path.insert(0,'scripts'); from onset_compare import val_folders; print(' '.join(f.name for f in val_folders(8,10000,0,top_n=10000,rank_by='playcount')))")
echo "folders: $FOLDERS"
for F in $FOLDERS; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json;print(json.load(open('data/vc4k/samples/$F/meta.json'))['difficultyrating'])" 2>/dev/null || echo 5.0)
  for T in 1.0 1.3; do
    NAME="ft1500-$F-d$D-T$T"
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/ft_f5_step001500.pt \
      --out "$OUT/$NAME.osu" --difficulty "$D" --temperature "$T" --seed 0 \
      --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/$NAME.osz"
  done
done
echo "=========== pooled style ==========="
python scripts/run_metrics.py \
  human='data/vc4k/samples/*/*.osu' \
  "formal5_T1=$HOME/vc4k_test/osz_cmp45/formal5-*-T1.0.osu" \
  "formal4_T1=$HOME/vc4k_test/osz_cmp45/formal4-*-T1.0.osu" \
  "ft1500_T1=$OUT/ft1500-*-T1.0.osu" \
  "ft1500_T13=$OUT/ft1500-*-T1.3.osu"
echo "================ done ================"

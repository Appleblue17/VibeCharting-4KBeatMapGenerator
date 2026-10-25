#!/bin/bash
# Test run for the output-side onset prior: fine-tune formal3 (configs/onset_ft.toml), then measure
# whether the position head moves onto the music (alignment probe + acceptance + burst/jack).
# A800 partition because a 3000-step fine-tune does not fit the 28-minute debug limit.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/onset_ft.sbatch'
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_onset
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/onset_ft_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/onset_ft_%j.err
#SBATCH -n 8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "================ train (formal3 + onset prior) ================"
python scripts/train_stage1.py --config configs/onset_ft.toml --device cuda
echo "================ attention probe ================"
python scripts/probe_attention.py data/vc4k/out/onset_ft.pt
echo "================ acceptance + swap, 8 charts ================"
python scripts/audio_alignment_report.py formal3=data/vc4k/out/formal3.pt onset=data/vc4k/out/onset_ft.pt \
  --charts 8 --limit 16400 --seed 0 --temperature 1.0 --device cuda --swap
echo "================ generate review songs ================"
OUT="$HOME/vc4k_test/osz_onset"; mkdir -p "$OUT"
for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  for T in 1.0 0.7; do
    echo "=== $F onset target=5.0 T=$T ==="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/onset_ft.pt \
      --out "data/vc4k/out/onset_${F}_T${T}.osu" --difficulty 5.0 --temperature "$T" --seed 0 \
      --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/onset_${F}_d5_T${T}.osz"
  done
done
echo "================ burst/jack density ================"
python scripts/density_report.py data/vc4k/out/onset_*.osu
echo "=== produced ==="; ls -la "$OUT"

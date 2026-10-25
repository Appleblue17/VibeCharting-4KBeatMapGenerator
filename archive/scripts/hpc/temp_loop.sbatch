#!/bin/bash
# (1) generate formal5 above T=1 to see whether the pair loop breaks with more entropy;
# (2) teacher-forced probe on the model's OWN generated prefix (formal4 and formal5) to confirm the
#     loop is context-driven degeneration rather than a generation-path artefact.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/temp_loop.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_tloop
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tloop_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tloop_%j.err
#SBATCH -n 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_temp"
mkdir -p "$OUT"
echo "=========== generate formal5 at higher temperature ==========="
for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json;print(json.load(open('data/vc4k/samples/$F/meta.json'))['difficultyrating'])" 2>/dev/null || echo 5.0)
  for T in 1.3 1.6 2.0; do
    NAME="formal5-$F-d$D-T$T"
    echo "=== $NAME ==="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/formal5.pt \
      --out "$OUT/$NAME.osu" --difficulty "$D" --temperature "$T" --seed 0 --device cuda --osz-dir "$OUT"
    mv "$OUT/$F.osz" "$OUT/$NAME.osz"
  done
done
echo "=========== pair metrics across temperatures (existing cmp45 + new) ==========="
python scripts/style_probe.py --chart "$OUT"/formal5-*.osu 'data/vc4k/cmp45/formal5-1412241_2911240-*T1.0.osu' 'data/vc4k/cmp45/formal5-1412241_2911240-*T0.7.osu'
echo "=========== teacher-forced on the model's own generated prefix ==========="
echo "--- formal5 on its own T=1.0 chart ---"
python scripts/probe_generated_prefix.py ours=data/vc4k/out/formal5.pt --song 1412241_2911240 \
  --chart 'data/vc4k/cmp45/formal5-1412241_2911240-*T1.0.osu' --device cuda --temperatures 1.0
echo "--- formal5 on its own T=1.6 chart ---"
python scripts/probe_generated_prefix.py ours=data/vc4k/out/formal5.pt --song 1412241_2911240 \
  --chart "$OUT/formal5-1412241_2911240-*T1.6.osu" --device cuda --temperatures 1.0
echo "--- formal4 on its own T=1.0 chart ---"
python scripts/probe_generated_prefix.py ours=data/vc4k/out/formal4.pt --song 1412241_2911240 \
  --chart 'data/vc4k/cmp45/formal4-1412241_2911240-*T1.0.osu' --device cuda --temperatures 1.0
echo "=== produced ==="; ls "$OUT"
echo "================ done ================"

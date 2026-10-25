#!/bin/bash
# Generate the 5 review songs from the 600-step tail model at one temperature, passed as $1.
#SBATCH -p debug
#SBATCH -J vc4k_trev
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_rev_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/tail_rev_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
T="${1:-1.0}"
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname) T=$T"; nvidia-smi -L
OUT="$HOME/vc4k_test/osz_tail600"; mkdir -p "$OUT"
for F in 1192653_2485225 1412241_2911240 197085_472953 200552_475385 1941403_4084392; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json,sys;print(json.load(open('data/vc4k/samples/'+sys.argv[1]+'/meta.json'))['difficultyrating'])" $F 2>/dev/null || echo 5.0)
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_tail_dbg.pt \
    --out "data/vc4k/out/tail600_${F}_T${T}.osu" --difficulty "$D" --temperature "$T" --seed 0 \
    --device cuda --osz-dir "$OUT"
  mv "$OUT/$F.osz" "$OUT/tail600_${F}_d${D}_T${T}.osz"
  echo "done $F T=$T"
done
echo "================ done ================"

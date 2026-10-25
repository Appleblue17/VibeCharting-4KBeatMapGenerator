#!/bin/bash
# Full-data 600-step NO-LOSS fine-tune, base selected by $1 (15|21). Generates 3 key songs and
# reports span/holds so truncation is caught immediately.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_ctrlfull
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrlfull_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrlfull_%j.err
#SBATCH -n 8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
BASE="${1:-15}"
if [ "$BASE" = "15" ]; then CKPT=data/vc4k/out/formal4_15000.pt; TAG=ctrl15full;
else CKPT=data/vc4k/out/formal4.pt; TAG=ctrl21full; fi
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "host=$(hostname) base=$BASE tag=$TAG"; nvidia-smi -L
python scripts/train_stage1.py --config configs/dbg_tail15.toml --device cuda \
  --tail-weight 0.0 --steps 600 --limit 10000 --init-from "$CKPT" \
  --out "data/vc4k/out/${TAG}.pt"
echo "================ generate key songs ================"
for F in 1412241_2911240 1941403_4084392 200552_475385; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json,sys;print(json.load(open('data/vc4k/samples/'+sys.argv[1]+'/meta.json'))['difficultyrating'])" $F 2>/dev/null || echo 5.0)
  python scripts/generate.py --osu "$OSU" --ckpt "data/vc4k/out/${TAG}.pt" \
    --out "data/vc4k/out/${TAG}_${F}_T1.0.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda
done
python - <<'PY'
import glob
for p in sorted(glob.glob('data/vc4k/out/ctrl*full_*_T1.0.osu')):
    times=[]; holds=[]
    for line in open(p, encoding='utf-8-sig'):
        parts=line.split(',')
        if len(parts)<6: continue
        try: t=int(parts[2]); typ=int(parts[3])
        except (ValueError, IndexError): continue
        times.append(t)
        if typ & 128:
            try: holds.append(int(parts[5].split(':')[0])-t)
            except (ValueError, IndexError): pass
    print('%-40s last %7d ms  holds %3d  maxhold %6d ms  notes %4d' % (p.split('/')[-1], max(times) if times else 0, len(holds), max(holds) if holds else 0, len(times)))
PY
echo "================ done ================"

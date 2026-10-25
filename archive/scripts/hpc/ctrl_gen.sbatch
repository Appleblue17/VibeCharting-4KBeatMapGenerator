#!/bin/bash
# Generate four long songs at T=1.0 from the no-loss control and report span/holds/notes.
#SBATCH -p debug
#SBATCH -J vc4k_ctrlgen
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrl_gen_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/ctrl_gen_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"
for F in 1412241_2911240 1941403_4084392 200552_475385 1192653_2485225; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json,sys;print(json.load(open('data/vc4k/samples/'+sys.argv[1]+'/meta.json'))['difficultyrating'])" $F 2>/dev/null || echo 5.0)
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/dbg_ctrl.pt \
    --out "data/vc4k/out/ctrl_${F}_T1.0.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda
done
python - <<'PY'
import glob
for p in sorted(glob.glob('data/vc4k/out/ctrl_*_T1.0.osu')):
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
    print('%-34s last %7d ms  holds %3d  maxhold %6d ms  notes %4d' % (p.split('/')[-1], max(times) if times else 0, len(holds), max(holds) if holds else 0, len(times)))
PY
echo "================ done ================"

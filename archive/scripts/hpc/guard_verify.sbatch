#!/bin/bash
# Verify the decode-time hold guard: generate the known abandoned-hold songs with the 21k model
# both unguarded and guarded (--max-hold-beats 32), capture the warnings, and compare max holds.
#SBATCH -p i64m1tga800u
#SBATCH -J vc4k_guard
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/guard_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/guard_%j.err
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
WARN="$HOME/vc4k_test/logs/guard_warn_${SLURM_JOB_ID}.log"
: > "$WARN"
run() {  # model_tag ckpt song max_hold
  local tag=$1 ckpt=$2 song=$3 mh=$4
  local osu d
  osu=$(ls data/vc4k/samples/$song/*.osu | head -1)
  d=$(python -c "import json,sys;print(json.load(open('data/vc4k/samples/'+sys.argv[1]+'/meta.json'))['difficultyrating'])" "$song" 2>/dev/null || echo 5.0)
  echo "=== $tag $song target=$d max_hold=$mh ==="
  python scripts/generate.py --osu "$osu" --ckpt "$ckpt" \
    --out "data/vc4k/out/guard_${tag}_${song}_mh${mh}.osu" --difficulty "$d" \
    --temperature 1.0 --seed 0 --device cuda --max-hold-beats "$mh" \
    2>&1 | tee -a "$WARN"
}
for S in 1192653_2485225 1412241_2911240 1941403_4084392 200552_475385 197085_472953; do
  run f21 data/vc4k/out/formal4.pt        "$S" 0
  run f21 data/vc4k/out/formal4.pt        "$S" 32
done
run f15 data/vc4k/out/formal4_15000.pt 1941403_4084392 0
run f15 data/vc4k/out/formal4_15000.pt 1941403_4084392 32
echo "================ guard warnings captured ================"
grep -h "hold guard" "$WARN" || echo "(no hold guard warnings)"
echo "================ hold summary ================"
python - <<'PY'
import glob, re
def stats(p):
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
    return (max(times) if times else 0, len(holds), max(holds) if holds else 0, len(times))
rows=[]
for p in sorted(glob.glob('data/vc4k/out/guard_*.osu')):
    last,n,maxh,notes=stats(p)
    m=re.search(r'guard_([a-z0-9]+)_([0-9_]+)_mh(\d+)\.osu', p)
    rows.append((m.group(1), m.group(2), int(m.group(3)), last, n, maxh, notes))
for tag,song,mh,last,n,maxh,notes in sorted(rows):
    print('%-4s %-18s guard=%-3d last %8d ms  holds %3d  maxhold %7d ms  notes %5d' % (tag,song,mh,last,n,maxh,notes))
PY
echo "================ done ================"

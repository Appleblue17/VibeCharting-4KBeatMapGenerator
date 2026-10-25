#!/bin/bash
set -e
cd /home/miniese/github/VibeCharting-4KBeatMapGenerator
CKPT=data/vc4k/out/formal4.pt
OSU=data/vc4k/samples/200552_475385/475385.osu
D=2.1129
for MH in 0 32; do
  echo "=== 21k 200552 max_hold_beats=$MH ==="
  PYTHONPATH=src .venv/bin/python scripts/generate.py --osu "$OSU" --ckpt "$CKPT" \
    --out "data/vc4k/out/guard_local_mh${MH}.osu" --difficulty "$D" --temperature 1.0 \
    --seed 0 --device cpu --max-hold-beats "$MH" 2>&1
done
echo "=== summary ==="
PYTHONPATH=src .venv/bin/python - <<'PY'
import glob
for p in sorted(glob.glob('data/vc4k/out/guard_local_mh*.osu')):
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
    print('%-40s last %8d ms  holds %3d  maxhold %8d ms  notes %5d' % (p.split('/')[-1], max(times) if times else 0, len(holds), max(holds) if holds else 0, len(times)))
PY
echo "=== done ==="

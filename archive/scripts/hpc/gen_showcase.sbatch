#!/bin/bash
# Render a few .osz from formal.pt so the output can be inspected/played. Three diverse val songs
# (same shuffle as the clean eval), each decoded at T=0 (F1-optimal) and T=1.0 (sampled default).
#SBATCH -p debug
#SBATCH -J vc4k_gen
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gen_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/gen_%j.err
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
mkdir -p "$HOME/vc4k_test/osz"
$HOME/vc4k/.venv/bin/python - <<PY
import random, sys
from pathlib import Path
sys.path.insert(0, "src")
from vc4k.samples import find_charts, set_key
charts = [c for c in find_charts(Path("data/vc4k/samples")) if c[1].stat().st_size > 0]
random.Random(0).shuffle(charts)
sets = sorted({set_key(f) for f, _, _ in charts})
val = {k for i, k in enumerate(sets) if i % 5 == 4}
cache = Path("data/vc4k/mel")
out = []
for f, o, a in charts:
    if set_key(f) not in val: continue
    if not (cache / (f.name + ".npy")).exists(): continue
    out.append(f.name)
    if len(out) >= 3: break
Path("/tmp/vc4k_songs.txt").write_text("\n".join(out))
print("songs:", out)
PY
while read -r F; do
  [ -z "$F" ] && continue
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  for T in 0 1.0; do
    echo "=== $F  T=$T ==="
    python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/formal.pt \
      --out "data/vc4k/out/gen_${F}_T${T}.osu" --temperature "$T" --seed 0 \
      --device cuda --osz-dir "$HOME/vc4k_test/osz"
    mv "$HOME/vc4k_test/osz/$F.osz" "$HOME/vc4k_test/osz/${F}_T${T}.osz"
  done
done < /tmp/vc4k_songs.txt
echo "=== produced ==="; ls -la "$HOME/vc4k_test/osz/"

#!/bin/bash
# v3 debug: 30 steps on 8 short charts to validate the warm start, RoPE, the wider cross-band, the
# checkpoint round trip and a short generation. Uses configs/v3.toml with a short-run override.
# Submit: scripts/hpc/ssh.sh 'sbatch ~/vc4k/repo/scripts/hpc/v3_dbg.sbatch'
#SBATCH -p debug
#SBATCH -J vc4k_v3dbg
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v3dbg_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/v3dbg_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "================ 30-step run ================"
python scripts/train_stage1.py --config configs/v3.toml --device cuda \
  --limit 24 --max-enc-tokens 16000 --steps 16 --accum 2 \
  --log-every 5 --save-every 15 --snapshot-every 0 --val-every 15 --val-loss-examples 2 \
  --out data/vc4k/out/v3_dbg.pt

echo "================ checkpoint contents ================"
python - <<'PY'
import torch
ck = torch.load("data/vc4k/out/v3_dbg.pt", map_location="cpu")
cfg = ck["config"]; st = ck["state_dict"]
print("rope", cfg.get("rope"), "layers", cfg.get("layers"), "cross_band", cfg.get("cross_band"))
print("has enc_pos", "enc_pos.weight" in st, "has dec_pos", "dec_pos.weight" in st)
print("enc layers", sum(1 for k in st if k.startswith("enc.layers.") and k.endswith("in_proj_weight")))
print("dec layers", sum(1 for k in st if k.startswith("dec.layers.") and k.endswith("in_proj_weight")))
print("params", sum(v.numel() for v in st.values()))
PY

echo "================ short generation ================"
OUT="$HOME/vc4k_test/v3_dbg"; mkdir -p "$OUT"
OSU=$(ls data/vc4k/samples/1941403_4143697/*.osu | head -1)
python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v3_dbg.pt \
  --out "$OUT/v3dbg.osu" --crop --n-bars 4 --max-windows 4 --temperature 1.0 --seed 0 \
  --device cuda --version "v3 debug" --osz-dir "$OUT"
ls -la "$OUT"

echo "================ done ================"

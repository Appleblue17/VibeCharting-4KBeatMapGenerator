#!/bin/bash
# WS-B attention-target ablation on the DEBUG queue. $1 = config path, e.g. configs/dbg_attnb1.toml
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/dbg_attn.sbatch configs/dbg_attnb1.toml'
#SBATCH -p debug
#SBATCH -J vc4k_attn
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_attn_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_attn_%j.err
#SBATCH -n 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
CFG="$1"
TAG=$(basename "$CFG" .toml)
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "host=$(hostname) cfg=$CFG tag=$TAG"; nvidia-smi -L
echo "================ train ================"
python scripts/train_stage1.py --config "$CFG" --device cuda
echo "================ attention probe ================"
python scripts/probe_attention.py "data/vc4k/out/${TAG}.pt"
echo "================ context ablation ================"
python scripts/probe_context.py "data/vc4k/out/${TAG}.pt"
echo "================ generate ================"
for F in 1412241_2911240 1941403_4084392 200552_475385; do
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  D=$(python -c "import json,sys;print(json.load(open('data/vc4k/samples/'+sys.argv[1]+'/meta.json'))['difficultyrating'])" $F 2>/dev/null || echo 5.0)
  for T in 1.0 0.5; do
    python scripts/generate.py --osu "$OSU" --ckpt "data/vc4k/out/${TAG}.pt" \
      --out "data/vc4k/out/${TAG}_${F}_T${T}.osu" --difficulty "$D" --temperature "$T" --seed 0 --device cuda
  done
done
echo "================ style ================"
python scripts/style_report.py --chart data/vc4k/out/${TAG}_*_T*.osu
echo "================ done ================"

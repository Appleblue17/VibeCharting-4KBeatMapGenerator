#!/bin/bash
# WS-A joint-state-head ablation on the DEBUG queue. $1 = joint | ctrl.
#   scripts/hpc/ssh.sh 'cd ~/vc4k/repo && sbatch scripts/hpc/dbg_joint.sbatch joint'
#SBATCH -p debug
#SBATCH -J vc4k_joint
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_joint_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/dbg_joint_%j.err
#SBATCH -n 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
ARM="$1"; [ -n "$ARM" ] || ARM=joint
if [ "$ARM" = "ctrl" ]; then CFG=configs/dbg_jointctrl.toml; TAG=dbg_jointctrl; else CFG=configs/dbg_joint15.toml; TAG=dbg_joint15; fi
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "host=$(hostname) arm=$ARM cfg=$CFG"; nvidia-smi -L
echo "================ train ================"
python scripts/train_stage1.py --config "$CFG" --device cuda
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
echo "================ calibration ================"
python scripts/probe_state_calibration.py "data/vc4k/out/${TAG}.pt" --charts 4 --limit 4000 --top-n 10000 --rank-by playcount
echo "================ done ================"

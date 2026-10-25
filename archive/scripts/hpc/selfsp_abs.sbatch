#!/bin/bash
# v4a.5: DAgger with the plan's absolute level (no centring), b=0 evaluation, no controller.
#SBATCH -p debug
#SBATCH -J vc4k_abs
#SBATCH -o /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/selfsp_abs_%j.out
#SBATCH -e /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/selfsp_abs_%j.err
#SBATCH -n 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:29:00
module load anaconda3
cd "$HOME/vc4k/repo"
source "$HOME/vc4k/.venv/bin/activate"
echo "host=$(hostname)"; nvidia-smi -L
echo "===== DAgger with absolute plan ====="
python scripts/hpc/train_self_prefix.py --ckpt data/vc4k/out/v4a4_planlevel_events.pt --prefix-dir "$HOME/vc4k_test/self_prefix" --out data/vc4k/out/v4a5_selfprefix_abs.pt --steps 150 --lr 1.0e-4 --accum 4 --self-prob 0.5 --no-plan-centre --device cuda
echo "===== b=0 generation on 8 songs ====="
OUT="$HOME/vc4k_test/v4a5_abs_b0"; rm -rf "$OUT"; mkdir -p "$OUT"
for spec in "1677199_4399292:5.62" "434405_937378:3.37" "1386965_2864883:4.37" "2163301_4562249:3.75" "2170099_4579796:2.14" "1557840_3182325:3.20" "1984411_4121559:3.81" "1359424_3618014:2.33"; do
  F=${spec%%:*}; D=${spec##*:}
  OSU=$(ls data/vc4k/samples/$F/*.osu | head -1)
  mkdir -p "$OUT/$F"
  python scripts/generate.py --osu "$OSU" --ckpt data/vc4k/out/v4a5_selfprefix_abs.pt --out "$OUT/$F/pred.osu" --difficulty "$D" --temperature 1.0 --seed 0 --device cuda --max-hold-beats 32 --plan-mode predicted 2>&1 | tail -1
done
echo "===== stars ====="
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/audit_compare.py --ours-root "$OUT" --ours-name pred.osu --base-root "$HOME/vc4k_test/v3" --songs "1677199_4399292 434405_937378 1386965_2864883 2163301_4562249 2170099_4579796 1557840_3182325 1984411_4121559 1359424_3618014" 2>&1
echo "===== window tracking ====="
PYTHONPATH="$HOME/vc4k/repo/src" ~/mapperatorinator/.venv/bin/python scripts/hpc/window_density.py --ours-root "$OUT" --ours-name pred.osu --songs "1677199_4399292 434405_937378 1386965_2864883 2163301_4562249 2170099_4579796 1557840_3182325 1984411_4121559 1359424_3618014" 2>&1 | tail -4
echo "================ done ================"

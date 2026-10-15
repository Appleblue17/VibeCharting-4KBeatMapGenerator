# Model card - 4K chart generator

## Recommended checkpoint

**data/vc4k/out/formal4_15000.pt** ("15k"). It is statistically indistinguishable from the 21k
continuation on alignment, has fewer hold defects, and needs no fine-tune. Chart-level numbers are
from the 30-chart held-out benchmark (temperature 1.0, seed 0).

| Property | Value |
|---|---|
| Params | 18,235,415 |
| Architecture | d_model 256, 4 decoder layers, nhead 4, band 16, enc_band 64, conv_stride 8, stem (1,2,2,2) |
| Tokenizer | R = 48 grid positions/beat, 4 columns, 5 per-key states |
| Objective | struct CE + pos CE + state CE + 0.5*density + 1.0*align (sigma 1.5); difficulty dropout 0.3 |
| Data | top-10000 charts by playcount; difficulty-reweighted sampling (rate 1.0, knee 4.0) |
| Training | 15,000 steps, lr 3e-4, accum 8, AMP, cached mel, whole-song |
| Inherits | formal3 (ISS-27 time embedding + supervised cross-attention alignment) |

## Generate a chart

Sampling is required: greedy argmax follows the marginal and collapses onto a coarse-grid template.
The hold guard force-closes a hold still open after --max-hold-beats beats and logs a warning per
correction (0 disables; default 32, against a human p99.99 hold of about 40 beats).

    PYTHONPATH=src .venv/bin/python scripts/generate.py --osu data/vc4k/samples/<setid>_<bid>/<bid>.osu --ckpt data/vc4k/out/formal4_15000.pt --out data/vc4k/out/chart.osu --temperature 1.0 --seed 0 --max-hold-beats 32 --osz-dir data/vc4k/out

## Benchmark (30 held-out charts, T = 1.0, seed 0)

| Model | corr(rows/bar, bar energy) | quiet fraction |
|---|---|---|
| Human reference | **+0.540** | 5.5% |
| formal4_15000 (15k) | +0.484 | - |
| formal4 (21k) | +0.459 | - |

Human reference and per-model row-ratio/swap are in [ABLATIONS.md](ABLATIONS.md). The benchmark
decodes every model on the same held-out charts and reports paired statistics.

## Known limitations

- **Alignment shortfall**: corr +0.484 vs human +0.540; all models over-produce rows
  (row ratio 0.75-0.79 vs human 0.746 on the same metric convention).
- **Difficulty conditioning is weak**: the pattern vocabulary at low targets leaks from the dense
  hard tail; reweighted sampling reduced but did not remove it.
- **Holds**: without the guard, decoders occasionally never emit a tail and decode_notes closes the
  hold at the chart's last row (abandoned holds up to about 106 s). The guard bounds this; see
  [ABLATIONS.md](ABLATIONS.md).
- **Head-to-head with Mapperatorinator** is done on 30 held-out charts: `dbg_ctrl.pt` wins by
  +0.063 corr (t=2.32, 22/30) and plain 15k ties; Mapperatorinator produces fewer rows and its holds
  are usually shorter. See [COMPARISON.md](COMPARISON.md). No human playability rating exists yet.
- **corr needs a reference chart** of the same song; reference-free metrics are not yet in place.

## Alternative checkpoints

| Checkpoint | What it is | Verdict |
|---|---|---|
| formal4.pt | 21k continuation of 15k | No alignment gain; worse holds. Not recommended. |
| ctrl15full.pt / ctrl21full.pt | 600-step no-loss fine-tunes on the full 10k data | Null vs 15k on 30 charts. |
| dbg_ctrl.pt | 600-step no-loss fine-tune on the 4000-chart subset from 15k | +0.040 over 3 seeds (t 1.97), seed-variable. Not a default. |
| dbg_tail_dbg.pt | 600-step fine-tune with the hold-tail loss | Fixed holds but truncated one song and lowered corr. Dropped. |

## Reproduce a benchmark

    python scripts/audio_alignment_report.py --charts 30 --temperature 1.0 ...

on the filtered held-out split; the exact command used for these numbers is in
scripts/hpc/eval_globs.sbatch (cluster-side).

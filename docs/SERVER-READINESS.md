# Status and server readiness

> Single source of truth for what is done and what must happen before a long training run on the
> server. Design decisions live in `ARCHITECTURE.md`; the running history is in
> `DEVELOPMENT-LOG.md`; the authoritative tokenizer spec is `LITERATURE-REVIEW.md` section 7.

## 1. Where we are

Stage 0 (GOCT baseline) is reproduced. Stage 1 now runs end to end **on the GPU** (first A800
pilot, 2026-10-09, job `12939189`, COMPLETED); the pipeline is proven, but the model is **not
usable yet**.

First A800 pilot (5000-chart shuffled subset: 4004 train / 987 val whole-song examples, 624
held-out songs; `d_model=256`, 4+4 layers, 17.5 M params, band 16 / enc 64, `--amp --accum 8`,
`--lr 3e-4`, 8000 steps = 16 epochs): train loss 12.61 -> 1.17, val 13.50 -> 1.47, but the curve is
flat from ~step 1500. Greedy **micro-F1 0.1087** (7,826 / 20,133 events). The new
`scripts/diagnose_stage1.py` gives an oracle-argmax F1 of 0.1334 and shows the decoder emits
**only quarter and 8th positions** - zero predictions for every off-grid subdivision (16th, 24th,
32nd, triplets; 41% of reference events). The earlier CPU figure of 0.1750 came from a different,
much smaller split and is not comparable (see the development log). **121 tests pass.**

**Update after the pre-retrain code review - do not steer the retrain by the pilot numbers above.**

The pilot predates two findings that change how it should be read.

1. **The decoder lost column identity.** `_state_input` summed one shared state embedding over the
   four columns, so `[tap, none, none, none]` and `[none, none, none, tap]` were the same input.
   Restoring column identity (`state_proj`) doubled state recall and lifted micro-F1 0.148 -> 0.205
   in a controlled ablation. `first.pt` predates the fix and cannot even load (see the log).
2. **Greedy argmax collapses to a deterministic template.** Every generated bar had exactly 8 rows
   (the 4 quarter + 4 eighth slots) on every song, fine subdivisions 0%. The pilot F1 therefore
   measured the template, not the model. Inference and the trainer eval now **sample** by default
   (`--eval-temperature 1.0`); under sampling the model reaches fine notes and an F1 above the
   pilot, but over-produces chords and still under-generates rows.

The review also fixed five defects: the encoder silently dropped every bar summary for ~8% of
charts, the POS mask used the first bar's meter for the whole song, `generate(max_steps=...)` could
index past the decoder position table, `bar_slots` did not partition the audio (bars truncated by a
mid-bar timing point drifted the summary windows and over-allowed POS), and the diagnostic
difficulty sweep was greedy. `bar_slots` now comes from the same rounded boundaries as the mel crop
and sums to the crop length exactly.

## 2. Stage-by-stage

| Stage | Scope | State |
|---|---|---|
| 0 | GOCT baseline reproduced on CPU (onset-F1 ~0.87) | **done** |
| 1 | Our tokenizer + audio front-end + model + training + inference | **pipeline done; under-scale** |
| 2 | Musical position: tempo / meter change + triplets | **done** (folded into the Stage 1 schema) |
| 3 | Difficulty fidelity + sparse-chart handling | **not started** |
| 4 | Style control | **not started** |
| 5 | Polyrhythm, long-form consistency, playability | **not started** |

### Stage 1 - done

- **Tokenizer** (`tokenizer.py`): bar-relative grid, `R = 48` positions/beat, `{BAR, POS}` head
  plus 4 per-key state heads, with a closing `BAR` as the terminator (no EOS); round-trips
  tempo/meter/triplet charts.
- **Audio** (`audio.py`): beat-aligned log-Mel, GOCT-exact; `load_mono` falls back to ffmpeg.
- **Dataset** (`dataset.py`): whole-song and fixed-bar examples, meter-aware `bar_slots`,
  sane-timing filter.
- **Model** (`model.py`, `attention.py`): configurable ConvNeXt-style stem, **sparse banded
  self-attention** (encoder window + per-bar summaries; decoder causal window + preceding BARs),
  per-bar summaries, difficulty conditioning, `BAR/POS` + 4 state heads, fixed-length decode,
  incremental KV cache.
- **Corpus** (`corpus.py`): live HF WebDataset reader (mania 4K, >= 50 notes, sane timing, zero
  key+slot collisions), `HF_ENDPOINT` support.
- **Training** (`train.py`, `scripts/train_stage1.py`): whole-song by default (`--crop` for
  windows), per-step JSONL logging, checkpoint/resume, validation cadence, length guard.
- **Inference** (`scripts/generate.py`): whole-song single pass with the KV cache, hold head/tail
  repair, `POS` masked by the current bar's actual slot span, `.osu` render, `.osz` packaging.
- **Evaluation** (`evaluate.py`): per-subdivision micro-F1 aggregation.
- **Correctness gates**: overfit-one-song, tokenizer round-trips, dense-vs-banded equivalence, the
  KV cache equals the uncached path, Stage 2 timing tests.

### Stage 1 - missing

- **Decode-loop quality.** The two causes are now known: lost column identity in the state input
  (fixed) and greedy argmax collapsing to the coarse-grid template (fixed by sampling). Remaining
  gaps under sampling: rows/bar ~9-10 vs 12.7 reference, and independent per-column state sampling
  over-produces chords (2.07 vs ~1.5 cells/row). Sample the head hot and the states cooler, or
  sample the joint pattern, and consider scheduled sampling.
- **The chart length is external.** EOS is gone; decoding emits a fixed bar count (the chart's at
  evaluation, the song's at generation). The model predicts neither where a chart ends nor how long
  it is, so generation over-decodes into the tail (median ~3 bars, ~3% of the chart); a length head
  is the natural next step. Duplicate POS rows are now impossible (a used-position mask forbids
  them).
- Loss balancing is parked. Inverse-frequency state weighting raises teacher-forced recall 0.18 ->
  0.50 and oracle F1 0.15 -> 0.24, but the recovered decodes over-predict 1.8-2.3x and still lose to
  the baseline. See the development log.
- The model under-fits train (oracle 0.31) as well as val (0.14); capacity and augmentation matter
  once the decode loop is fixed.
- Variable-length batching/padding and length bucketing; augmentation; subdivision loss weighting;
  label smoothing; difficulty balance.
- Hyperparameters and model scale for the server run.
- Difficulty regressor, hold-length/density stats, comparison to GOCT / Mapperatorinator.

## 3. Path to server training

### 3.1 Hard blockers

- [x] **GPU path.** `--device` (default `auto`) moves the model and tensors, and `--amp` adds
      autocast + GradScaler; both CLIs and the training loop honour it.
- [x] **Server access.** Login works (Slurm 23.02.3); the `debug` queue accepts jobs and an A40 is
      allocatable. Credential handling and the wrapper: `HPC.md`.
- [x] **Server environment.** CUDA env `~/vc4k/.venv` (py3.11, torch 2.14.1+cu126), the
      16,400-chart corpus (22 GB) and a warm mel cache exist on the cluster, and the A800 pilot ran
      to completion. The private runbook is `docs/HPC.md` (git-ignored, never committed).
- [x] **Throughput (first cut).** `--accum N` averages N micro-batches per optimizer step (a
      padding-free effective batch). Variable-length padding/bucketing is still open.
- [ ] **Length guard.** `--max-enc-tokens` still skips long songs even though banded attention
      makes them feasible; `max_bars` is now 1024 (corpus max 473), so the guard can be relaxed.
- [ ] **Hyperparameters.** lr, schedule, epochs, hidden size (GOCT used 3+3, hidden 256, 8 heads;
      larger did not help there), band widths, stem strides.

### 3.2 Data and objective

- [ ] Decide corpus size and disk budget.
- [ ] Keep the filters: mania 4K, >= 50 notes, sane timing, zero key+slot collisions.
- [ ] Mirror augmentation (x4).
- [ ] Subdivision loss weighting and label smoothing 0.02.
- [ ] Balance the difficulty distribution; sparse low-difficulty charts are a known failure mode.

### 3.3 Evaluation and licensing

- [ ] Difficulty regressor for conditioning fidelity.
- [ ] Hold-length and density statistics.
- [ ] Compare against Stage 0 GOCT and Mapperatorinator.
- [ ] Data licensing (osu-terms) and storage estimate.

## 4. Verdict

The GPU pipeline is ready and has now run a full pilot: device/AMP/accum, resumable checkpoints,
JSONL logging, whole-song training, checkpoint reload and greedy eval all work on an A800. The
pilot also did its job as a diagnosis: plain teacher-forced cross-entropy on a 768-way flat
position head **collapses onto the coarse grid** (quarter/8th only) and the per-key state head
reaches only 0.65 accuracy, so micro-F1 stalls at ~0.11 and more steps or epochs do not help.

A **formal** run therefore waits on the objective/schema work in 3.2 (factor or reweight the
position head, weight and label-smooth the state loss, add augmentation and difficulty balance) -
**not** on more compute or a longer queue. Prototype those on the free `debug` slot and confirm the
collapse is gone before spending another A800 allocation.

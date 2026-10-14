# Ablations - training objectives, data, and base depth

Curated synthesis of the run series recorded in data/hpc/STATUS.md. Every arm keeps the architecture,
objective core and sampler fixed and changes one factor. The headline metric is
audio_alignment_report: per-bar corr(rows/bar, bar energy), row ratio against the same-song human
chart, quiet fraction, and the audio-swap check. Human reference on the 30-chart benchmark is
corr +0.540, ratio 0.746, quiet 5.5%.

## 1. Summary of arms

| Arm | Change | Verdict |
|---|---|---|
| 21k vs 15k | +6000 training steps | No gain: 0.459 vs 0.484 (paired -0.025, t -0.79); worse holds |
| Chord-count loss | penalise expected chord width | Inert: teacher-forced expected/true active keys 1.001 (15k) / 1.012 (21k), so ~zero gradient |
| Jack penalty | penalise same-column repeats within 1/4 beat | Ineffective, made jacks worse (jack_frac 0.208 vs 0.018 on BLACK) |
| Hold-tail loss | extra -log P(HOLD_TAIL) at true hold ends | Unnecessary and harmful at full recipe: truncated one song to 49% and lowered corr (0.59 vs 0.64 control) |
| Short fine-tune (no loss) | 600 steps from 15k | Small, seed-variable, borderline: +0.040 over 3 seeds (t 1.97); significant at 2 of 3 seeds |
| Long fine-tune | 2000 steps from 15k | Over-applies; tail variant over-shortens holds and does not reproduce the 600-step gain |
| Full-data fine-tune | 600 steps, 10k charts | Null: gap to the 4000-chart subset +0.063 (t 1.93) |

## 2. Base depth and data (30 charts, no-loss fine-tune)

| base \ data | x4000 (seed 0 / 1 / 2 to mean) | x10000 |
|---|---|---|
| 15k | 0.558 / 0.545 / 0.469 to **0.524** | 0.461 |
| 21k | 0.548 / 0.532 / 0.447 to **0.509** | 0.478 |
| base alone | 15k **0.484**, 21k **0.459** | |

Paired, n = 30:

- 15k x4000 mean - 15k = **+0.040 (t 1.97)** - borderline
- 21k x4000 mean - 21k = +0.050 (t 1.28)
- **21k - 15k = -0.025 (t -0.79)** - no difference
- 21k x4000 - 15k x4000 = -0.014 - the base does not matter to the fine-tune
- 15k x4000 - 15k x10000 = +0.063 (t 1.93)

## 3. Holds

Human hold lengths over 205 charts / 45,926 holds: p50 0.5 beats, p99 5 beats, p99.9 15 beats,
p99.99 about 40 beats, max 104 beats. Holds longer than 32 beats are 0.015% of real holds.

- **Abandoned holds** happen because the tokenizer allows NONE inside a hold and the decoder only
  closes on HOLD_TAIL; decode_notes then closes the stale head at the chart's last row. They occur in
  both bases but 21k is far worse (max holds 327 / 115 / 37 beats on individual songs vs human 12-16).
- Short no-loss fine-tunes repair the giant holds, but the repair is **not reliable across seeds**:
  after fine-tuning, one song (Digi) still holds 6.6-16.9 s in most seeds while another is always fine.
- The hold-tail loss fixed holds at 600 steps but truncated one 200 s song to 49% and lowered corr;
  at 1200 steps it degraded further. Dropped.
- The **decode-time hold guard** (scripts/generate.py --max-hold-beats, default 32) is the
  deterministic fix: it force-closes an open hold on the first row past the limit and logs a warning.
  It cannot truncate a chart and does not change training.

## 4. Chord and jack follow-ups

- The chord-count loss was a false lead. The "2.05 generated active keys vs 1.42 true" figure was a
  free-running / exposure-bias effect. A teacher-forced CPU probe gave expected/true 1.001 (15k) and
  1.012 (21k): the state softmax is already calibrated in expectation, so the loss is inert.
- The jack penalty had a real target (teacher-forced same-column repeat rate above argmax) but at 600
  steps produced jack_frac 0.208 vs the 15k baseline 0.018 and was dropped.

## 5. Methodology findings

- **8 charts was too small.** The 8-chart "best model" (corr 0.64) collapsed to a seed-dependent
  +0.04 at 30 charts. The benchmark was raised to 30 charts for this reason.
- **Run/seed variance dominates small effects.** Only the 15k-base / 4000-chart recipe at seeds 0-1
  looks real.
- **"Subset beats full" is confounded.** The subset is a shuffled 40% of the same top-10000 charts,
  so the (non-significant) gap likely reflects more passes/epochs, not data quality.
- **Inference benchmarking is not cheap.** Each model-chart is a full autoregressive whole-song
  decode plus a swap second pass, about 8.8 s/model-chart; 30 charts x ~11 models is about an hour.
  --swap and chart count are the runtime levers.
- **One run silently produced no output** because the generation path referenced tail15.pt while the
  model was saved as dbg_tail15.pt. Always confirm the checkpoint path a job actually uses.

## 6. Bottom line

- Use plain 15k as the production model.
- The 21k continuation is a net negative (no alignment gain, worse holds).
- Chord, jack and hold-tail losses did not help; the no-loss short fine-tune is the only arm with a
  positive, and it is small and seed-dependent.
- The real defect was deterministic hold termination, now handled by the decode-time guard rather
  than by training.
- Still open: the alignment shortfall, weak difficulty control, and a head-to-head benchmark against
  Mapperatorinator.

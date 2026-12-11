# Remaining experiments

Status: 2026-12-11. Blind packages are complete. The 30-song v5/Mapperatorinator comparison,
the 15-song 3-seed variance run, and the bar-gate/inference-guard ablation are complete. The HPC
GPU queue is not used. Priorities are about what the report needs, not what would be interesting
in general.

## P0 - needed for the main claims

### 1. Blind-test packages and single-rater pilot

- 15 held-out songs; three charts per song (human, Mapperatorinator, ours).
- Ours uses v5 stage2 with the early-BAR gate (0.5) and min-gap repair.
- Package A/B/C with stripped metadata; randomize labels per song.
- Run the questionnaire in [BLIND-TEST-QUESTIONNAIRE.md](BLIND-TEST-QUESTIONNAIRE.md).
- Report descriptive rankings and failure audit only; label as a pilot.

### 2. v5 vs Mapperatorinator on 30 held-out songs

- Same audio/timing, same target star, same seed.
- Automatic: star signed/abs/slope, MSD Overall, hold, ident_run, one-hand, rep25, density.
- Cost: wall time and peak memory.
- This is the main system comparison; the 15-song blind set is a subset for human evaluation.
- Result (30 songs): ours star abs 0.51 / signed +0.16 / slope 0.92, MSD 1.63, hold 0.192,
  ident 4.00/12, one-hand 4.00/13.9, rep25 0.067. Mapperatorinator: star abs 0.23 / signed +0.13,
  MSD 1.20, hold 0.191, ident 3.10/6, one-hand 2.62/30.2, rep25 0.051. Ours is ~5x faster on the
  same 15-song subset (19.4s vs 103.6s). Mapperatorinator remains stronger on chart quality.

### 3. Bar-gate ablation

- v5 stage2, same seed, gate 0 vs 0.5 on the 15-song eval.
- Result (15 songs, seed 0): gate 0.5 vs 0 gives star abs 0.45 vs 0.41, one-hand max 13.9 vs 6.5,
  early-bar 0.5% vs 2.3%, max hold 10.0 vs 16.5. The gate trades a longer worst-case one-hand run
  for fewer truncated bars. Early-closed bars are themselves a quality failure, so production keeps
  gate 0.5; gate 0 is a playability-only ablation.
- Also run repair off (rep25 0.063 vs 0.057, star abs 0.47 vs 0.45) and hold guard off
  (identical; max hold 10.0 < 32, so the guard never triggers on this split).

## P1 - strengthens the metric and robustness claims

### 4. Seed variance

- v5 stage2 on eval15 with seeds 0/1/2.
- Result: star abs 0.45 / 0.62 / 0.70 (mean 0.59, s.d. 0.13); MSD 1.35 / 2.36 / 2.55; hold
  0.202 / 0.217 / 0.188; ident max 9 / 7 / 39; one-hand max 13.9 / 9.9 / 9.8; rep25 0.058 /
  0.072 / 0.125. Seed 2 has a 39-row ident loop on 1072867_2245375.

### 5. Inference-component ablations

- min-gap repair on/off (same checkpoint and seed);
- hold guard 32 on/off;
- bar gate 0/0.5 (overlaps experiment 3);
- report which failures each component fixes and its side effects.

### 6. Metric corruption tests

- Inject controlled failures into a human chart: loop collapse, same-column min-gap violation,
  hold removal, chart-wide timing shift.
- Check that the intended metric responds and legitimate transforms (mirror, hand swap) do not.
- This is the construct-validity evidence for the metric suite; follow the spirit of ChartGenEval.

### 7. Metric-human correlation from the pilot

- Correlate pilot rankings and ratings with metric rankings.
- Report Spearman/pairwise agreement with confidence intervals, but label N=1 as a pilot.
- Use the failure audit to check whether metric warnings match the rater's identified failures.

## P2 - useful but not blocking the report

### 8. Joint vs independent state head

- Needs a controlled training run or an existing checkpoint; expensive.
- If no checkpoint exists, report the v2 evidence (chord entropy and jack rate) and mark the
  comparison as historical/limited.

### 9. Banded vs dense attention

- Needs a dense-attention run or a controlled inference variant; may OOM on long songs.
- If not run, state the efficiency argument and the chunked-union kernel measurements, and do not
  claim a quality win.

### 10. Full human study

- 10-15 participants, 30 held-out songs, balanced Latin square, Bradley-Terry analysis.
- Explicitly future work; the report only includes the single-rater pilot.

### 11. Style control sweep

- Existing 6-song x 2-seed x cfg2 sweep is enough for the exploratory claim.
- Do not add new style experiments unless the report needs a specific reviewer-facing ablation.

## Out of scope

- New backbone or tokenizer.
- Variable-BPM generation in audio mode.
- Public web deployment.
- Claims of state-of-the-art on metrics not measured.

# Remaining experiments

Status: 2026-12-11. Blind-test generation is running on the V100: our 15 charts are complete and
Mapperatorinator v32 is filling in the remaining charts. The HPC GPU queue is not used. This list
records the experiments to run after the blind packages are complete. Priorities are about what the report
needs, not what would be interesting in general.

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
- Existing 5-song latency bench used v4a21, not v5; rerun with the final checkpoint.

### 3. Bar-gate ablation

- v5 stage2, same seed, gate 0 vs 0.5 on the 15-song eval.
- Report note count, early-bar rate, star, hold, ident, one-hand.
- The gate is new; the report needs its own evidence rather than borrowing the two-song probe.

## P1 - strengthens the metric and robustness claims

### 4. Seed variance

- v5 stage2 on eval15 with seeds 0/1/2.
- Report mean and spread for star, MSD, hold, ident, one-hand, rep25.
- Current stage2 numbers are seed 0 only.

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

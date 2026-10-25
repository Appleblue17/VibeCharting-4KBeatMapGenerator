# Changelog

Newest first. Versions follow the milestone tags; `v1.x` is the plan-head research line on top of
v3. Details of failed v4 experiments are in [ISSUE-V4.md](ISSUE-V4.md).

## Unreleased - v4a.4 / v4a.5 / v4a.6

### Added

- Head-only plan calibration on frozen v3 features: window Huber + chart-level absolute loss,
  events/row target (tap + hold-head + hold-tail; `HOLD_BODY` excluded).
- `plan_global_context`: append the whole-song pooled memory to each window before the head.
- Self-prefix (DAgger) utilities in `src/vc4k/selfprefix.py`; decoder fine-tune with a 50%
  teacher-forced mix.
- Diagnostics: struct-margin probe, plan gain/follow probes, plan rate check.

### Fixed

- Self-prefix joint-state loss divided by the sequence length instead of `COLUMNS` (~500x too
  small on the state head).
- Teacher-forced half of DAgger built without a plan profile and called with `plan_weight=0`, so
  it had no plan conditioning; it now uses the frozen head predicted plan.
- Moment matching used cell counts after the target moved to events; added event/note buffers.

### Changed

- The additive logit bias is deprecated as a level control: the struct head is saturated
  (margin ~10 vs a ~0.8 plan shift) and the bias is one-sided. The target-rate blend is a
  diagnostic only. The budget hypothesis is not adopted; next step is a clean joint training of
  v3 + plan head (`PLAN.md`).

## v1.3 - v4a.3 (2026-10-23)

- Count diagnostics, struct-bias control, self-prefix probe.
- Established that the hidden plan projection is dead (predicted = mean = rolled).
- Confirmed the logit bias changes output but makes charts sparser.

## v1.2 - v4a.1 (2026-10-23)

- Logit-aligned plan injection: rows channel shifts the BAR/POS margin, cells channel tilts the
  joint state; one learnable scale per channel.
- No-plan control (A0), moment-matching loss (A2), plan interventions (zero/mean/rolled/oracle).
- Found the injection is causally active but under-generates; the A0 control is not neutral.

## v1.1 - v4a (2026-10-23)

- Windowed plan profile: 8-bar windows, (rows/bar, cells/row, hold fraction) per window.
- `predict_plan` head on pooled encoder memory; hidden injection with a zero-initialised
  projection; teacher schedule and plan dropout.
- 3000-step fine-tune from v3; 30-song audit improved stars and loops, but the plan path was
  later shown to be inert.

## v1.0 - v3 (2026-10-23)

- RoPE replaces the `enc_pos`/`dec_pos` tables; depth 6+6; `cross_band` 32 -> 128; full-corpus
  training with a flattened difficulty reweight (rate 0.3, knee 5.0).
- 13,688,692 parameters; about 10 s of cross-attention context per row.
- `v3.pt` is the current generation checkpoint.

## v0.5 - formal5 + ft1500 (2026-10-19)

- Joint 5^4 state head; banded cross-attention v2 (audio-only encoder, no summary tokens).
- Whole-song training and inference; `ft1500` is the warm-start baseline for v3.
- Best pre-v3 blind comparison: 2-2 vs Mapperatorinator and human, mean rank 2.00 vs 2.25.

## v0.4 - formal4 (2026-10-14)

- Decode-time hold guard; `.osz` packaging; lazer v128 support; segment repair.
- 15k checkpoint (`formal4_15000.pt`) was the previous recommended model.

## v0.3 - formal3 (2026-10-12)

- Supervised cross-attention alignment (ISS-27); time embedding (`dec_bar_pos`, `dec_inbar_pos`).
- Alignment correlation 0.08 -> 0.48 (human 0.55).

## v0.2 - formal2 (2026-10-11)

- Whole-song sequences, banded sparse self-attention, incremental KV cache.
- Corpus streaming (`project-riz/osu-beatmaps`), beat-aligned 1/48-beat Mel, mel cache.
- First stable 30-chart benchmark and difficulty conditioning.

## v0.1 - initial pipeline

- Stage 0 GOCT reproduction (CPU) as the baseline.
- Bar-relative tokenizer at R=48, 4 columns, 5 per-key states; `.osu`/`.osz` writers.
- First encoder-decoder model, overfit-one-song test, corpus filters and timing validation.


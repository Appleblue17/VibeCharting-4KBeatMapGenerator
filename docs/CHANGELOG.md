# Changelog

Newest first. Versions follow the milestone tags; `v1.x` is the plan-head research line on top of
v3. Details of failed v4 experiments are in [v4/ISSUE-V4.md](v4/ISSUE-V4.md).

## 2026-12-11 - early-BAR gate

### Added

- Inference-time early-BAR gate: when the decoder tries to close a bar that already has rows but
  is still before `--bar-gate` of the bar, BAR is masked so the model continues the bar's own
  rhythm until it passes the gate. Existing early rows are kept; the model is not forced to jump
  to the midpoint. Empty bars stay empty; the guard can add rows to a quiet rest, so it is
  configurable and `0` disables it.
- `GenerateRequest.bar_gate` / `bar_gate_min_rows`, CLI `--bar-gate` / `--bar-gate-min-rows`,
  a web-panel "Fill early-closed bars" field, and the same flags in `scripts/v5/generate.py`.
- `scripts/v5/bar_coverage.py` and `scripts/v5/eval_bar_gate.sh` diagnostics.

 On `415886_901049` at the same seed/temperature, bars ending before mid-bar fell from 21.8% to
 0.8% (human 3.8%), with notes 1510 -> 1629 (human 1421). On `1128596_2357883` the gate changed
 1909 -> 1893 notes and 7.0% -> 1.0% early bars (human 7.9%), so real rests are only lightly
 affected.

## 2026-12-11 - documentation aligned to v5

### Changed

- `ARCHITECTURE.md` and `MODEL-CARD.md` now describe v5 stage2 (style + window plan, 18.6M
  parameters, 1,854 training charts), not v3/v4a.
- `PLAN.md` now records the closed v5 line and the report phase; the old v4 plan is preserved at
  `v4/PLAN.md`.
- `README.md`, `docs/README.md`, `TOKENIZER.md`, `PRODUCT.md` and `VERSIONS.md` point at the v5
  model, CLI, evaluation and historical archive.
- Added `v5/EVALUATION.md`: consolidated held-out, MSD, style and repair numbers.

## 2026-12-11 - product CLI and local web panel

### Added

- `vc4k generate` CLI with two input modes: constant-BPM audio, or a source `.osu`;
- shared `vc4k.inference.ChartGenerator` pipeline used by CLI and web;
- FastAPI web panel (`vc4k.web:app`) with upload, job polling and `.osz` download;
- `.osz` packaging goes through the audio transcode guard, so Opus-mislabeled files become
  playable MP3;
- default inference starts at the audio/timing bar 0 rather than the source chart's first note;
- inference min-gap repair is on by default.

See [PRODUCT.md](PRODUCT.md).

## 2026-12-10 - v5 / v6 / v7 model line

### Selected

- **`v5_stage2.pt` is the current best generator.** It is a 7D normalized-MSD style model
  trained on 1.8k charts, with 10k stage-1 steps plus 1k stage-2 plan-authority steps.
- Full eval15 (15 held-out sets, seed0): star abs 0.43, MSD Overall abs 1.32, hold 0.218,
  `ident_run` 4.13 mean / 9 max, one-hand 2.67 mean / 6.5 max, rep25 0.064.
- Second independent held-out set (the other 15 held-out sets): star abs 0.55, MSD abs 1.85,
  hold 0.181, ident 3.73 / 12, one-hand 2.53 / 5.0, rep25 0.096. The model degrades on harder
  songs but does not collapse.

### Experiments

- **v6 stage 1 (8k charts, raw 7D MSD style):** architecture identical to v5, but raw style
  inputs plus the zero-initialised output made the style embedding effectively dead
  (real-input norm ~0.02 vs v5 ~1.8). Base quality on the 3-song probe was comparable to v6
  but did not beat v5 stage2. Not promoted.
- **v7 stage 1 (8k charts, 8D style):** 7 normalized MSD dimensions plus
  `hold_notes / total_notes * 5`. Stage-1 step8000 was slightly better than v5 stage1 on the
  3-song probe (star abs 0.23 vs 0.29; MSD abs 1.11 vs 1.42), and broadly tied v6 stage1.
- **v7 stage 2 (2k steps, checkpoints every 200):** step400 and step2000 were evaluated on the
  full eval15. Step400: star abs 0.58, MSD abs 2.47, hold 0.162, ident 5.53 / 15, one-hand
  3.67 / 8.5, rep25 0.129. Step2000: star abs 0.71, MSD abs 2.76, hold 0.114, ident 7.93 / 23,
  one-hand 4.78 / 27.7, rep25 0.151. Both are worse than v5 stage2.
- The two songs where v5 failed most (`2170099_4579793`, `434405_936047`) were re-run with
  v7 stage1 / stage2 400 / 1600. v7 stage2 400 is much better on those two (average dstar
  +0.16 vs v5 +1.60), but this is a different failure set, not an overall win.

### Decision

- Keep `v5_stage2.pt` as the production generator.
- Archive `v7_stage2_8k_step400.pt` and its parent `v7_stage1_8k_step8000.pt` as experiment
  checkpoints. Do not use v7 for base-quality generation.
- Model checksums and backup paths are in [MODELS.md](MODELS.md).

## Unreleased - v4a.4 through v4a.21

### Added

- v4a20 (2026-10-30): 900-step plan-free fine-tune on 150 hard prefixes. Three-seed 15-song
  result: star +0.32/0.78, slope 1.19, `ident_run` max 20.7, hold 0.062. The step-300 checkpoint
  is worse (star +0.78/0.98, `ident_run` max 56), so the ident tail is not overfitting.
- Contrast construction: `loop_cut_rows` now emits an `entry` cut after the first row of an
  identical run when the human breaks immediately, plus approach/recovery cuts around the human
  break. Contrast is restricted to before/entry/inside and sampled uniformly; after/random remain
  CE-only. The old 150-song pool goes from 588 to 697 unique contrast pairs (84% inside).
- 250-song census cohort and 400-song next-run scripts (`selfsp_census250.sbatch`,
  `selfsp_train_next.sbatch`).
- Head-only plan calibration on frozen v3 features: window Huber + chart-level absolute loss,
  events/row target (tap + hold-head + hold-tail; `HOLD_BODY` excluded).
- `plan_global_context`: append the whole-song pooled memory to each window before the head.
- Self-prefix (DAgger) utilities in `src/vc4k/selfprefix.py`; decoder fine-tune with a 50%
  teacher-forced mix.
- Diagnostics: struct-margin probe, plan gain/follow probes, plan rate check.
- Debug run (2026-10-26): current v3 + v4a.4 path on 6 training / 2 held-out songs, 40 self-prefix
  steps. The plan path is causal after training, but the level is not solved; see
  [EVALUATION.md](v4/EVALUATION.md).
- `plan_match_loss` wired into the self-prefix and teacher-forced halves; `--match-weight`,
  `--plan-level-weight`, optional `--slow-lr` for encoder/head, and opt-in freeze flags in the
  DAgger script. A 40-step debug found the term alone insufficient; see the arm table in
  [EVALUATION.md](v4/EVALUATION.md).
- 300-step/20-song self-prefix + match + plan-head chart-level run with encoder/head lr 1e-5:
  star error -0.57/0.68 vs v3 +0.72/0.80, loops fixed, but under-generates rows/notes. Evidence
  only, `v4a7_match_long.pt`.
- Oracle-plan diagnostic: even with the human plan supplied, 2170099 stays at 3.46 rows/bar and
  434405 at 7.80; 1677199 fixes rows but not cells. The decoder row/cell path is the next bottleneck;
  no match-weight sweep or formal run until the interface changes.
- Plan-embedding short run (`13338837`): logit bias removed; 300 steps, star abs 0.62 vs 0.68 for
  the logit run and 434405 rows 8.08, but 2170099 stays 3.37 in predicted/zero/oracle and cells
  remain low. Interface alone is not sufficient.
- Teacher-forced count probe on the embedding checkpoint: E[rows] ratio 1.002 (2170099 1.039), but
  generated notes were 0.848 of human (the old 0.746 used `gold_cells` as the denominator, which
  includes hold tails). The level failure is exposure bias on the model's own prefix, not the plan
  head/embedding. See [EVALUATION.md](v4/EVALUATION.md).
- 3000-step iterative DAgger with prefixes from the current v4a8 policy (`13339369`): star
  +0.08/0.53 vs v3 +0.72/0.80, 2170099 1.95 vs 2.14, rows 9.70/cells 1.58; 1677199 and low holds
  remain. The run is data-limited (20 songs, train loss 0.0018).
- Formal 8000-step full-corpus DAgger (`13342212`, 16,290 teacher charts + 1k current-policy
  prefixes) finished in 5:42. On the 30-song set: star **+0.56/0.78**, slope 1.33 vs v3
  +0.74/0.95/slope 1.64; plan head rows +0.6%, cells -0.6%, window r 0.884; teacher-forced
  rows/cells 0.998/0.999. The gate is still missed (signed > +0.3, slope > 1.3), and the decoder
  misses the plan within songs (1347618 10.89 rows/bar under a 14.13 plan; 2163301 16.61 under
  10.16; 1386965 2.19 cells/row and 0.344 jack). The old 8-song subset regresses to +0.81/1.04, so
  its earlier +0.08/0.53 did not generalise.
- Oracle/plan-strength probe (`13351589`) on the three worst songs: oracle fixes rows
  (1347618 10.89→14.11; 2163301 16.61→8.95) and a x4 `plan_proj` also moves 2163301 to 9.77, so the
  trained plan projection is weak for rows. But oracle leaves cells/jacks high (1347618 cells 2.42,
  star 9.61; 1386965 star 6.64), so row conditioning alone cannot meet the star gate.
- `src/vc4k/repetition.py`: rhythm-aware top-k row n-grams, union/repeat coverage, and loop-cut
  discovery. `audit_compare.py` now prints pattern warnings for human/base/ours.
- DAgger coverage: `self_pair` accepts explicit BAR cuts; `train_self_prefix.py` samples random
  cuts plus cuts inside detected loops (`--self-cuts`), instead of only 50%/75%.
- Contrastive repetition loss: `self_pair(..., continuation="generated")` builds a loop negative;
  `--repeat-weight` adds a margin loss ranking the human continuation above it. Off by default.
- Loop-aware DAgger debug (`13354856`, 400 steps, 20 songs): loop cuts alone reduce Tenkai
  top-16 65→7 and 1347618 66→9; contrast 0.2 reduces them to 1/2. Contrast also fixes 1347618's
  star (9.45→5.39) but overshoots Tenkai (4.51→5.32), so the weight needs a 0.05/0.1 sweep and an
  old-cut control before a formal run. A 1000-step/113-song contrast run (`13355624`) removes
  both loops (65→4, 66→3) and puts Tenkai at 4.53 vs 4.24; held-out star drift remains (2019520
  10.02, 2170099 3.06), so full-corpus training is still required.
- Full-corpus loop-aware DAgger (`13355888`, v4a15): 1k v4a9 prefixes + full teacher, loop cuts,
  contrast 0.2, 10% loop-prefix oversampling. 30-song star +0.53/0.69, slope 1.05, 0/30 pattern
  warnings; top-16 distribution median/p90/max 1/1/1 vs v4a10 1/24/66; key loops top-16 count 1. Signed +0.53 still misses
  the gate; candidate, not final.
- Pattern-level repetition probe (`13351858`): Tenkai repeats the two-chord cycle `[0,1]`/`[2,3]`
  65 times (bars 42–64; 158 unique rows, 10.5%), while its human chart's top 16-row pattern occurs 4 times.
  No-cache/no-logit/top-k are identical; seed/temperature/plan/role change it, so it is a sharp
  decoder mode, not a cache bug. The loop lies before the 50%/75% DAgger cuts and is masked.
  Across 30 songs, v4a10 top-16 n-gram p90 24/max 66 vs human p90 5/max 25; the tail is heavier
  even though the median is fine.
- Plan-authority diagnostic: `--plan-gain` on `generate.py` and `train_self_prefix.py` scales the
  projected plan (and its detached match target) without changing checkpoint weights. Probe
  `13369507` shows gain 2 improves produced/plan 1.169→1.006 and the slope/intercept
  0.662/5.92→0.845/1.88, but stars do not follow; plan rows are controllable, texture is not.
  The consistency target stays detached, so the plan head is not fitted to the decoder's errors.
- Tests: plan gain is applied in both cached and uncached generation and in the training losses
  (239 pass).

### Fixed

- Generation no longer starts inside a leading negative bar that is almost entirely before the
  audio (`first_audible_bar`, 1/8-beat minimum). This removes the negative-time notes and the
  empty first bar on Shoujo A; charts with a real pre-timing lead-in keep their negative bar.
- `scripts/generate.py` now has a `--no-cache` diagnostic; on Tenkai it reproduces the cached chart
  exactly, ruling out the KV cache as the repetition cause.
- Self-prefix generator was created on CUDA but `batch_loss` draws its scalar probability on CPU,
  crashing the first step; it is CPU-backed now.
- Restored the live `scripts/hpc/gen_prefix.py` for the current `build_model` signature, with a
  `--songs` fast path for debug runs.
- The plan bias no longer disappears in teacher-forced forward when `time_embed=False`.
- `--freeze-encoder` now also freezes `diff.*` and `bar_pos.*`; freezing only `enc.*`/`stem.*`
  still let the “frozen” head move 12–24% on rows/bar in 40 steps.
- `plan_match_loss` now masks the self-prefix continuation and drops partially masked windows;
  both training halves match the plan actually fed to the decoder instead of gold in one half and
  predicted in the other.
- Added a generation-level causal test that a strong plan changes the generated stream, plus a
  window-mask test for the match loss.
- `count_probe.py` printed a removed `inject` field and crashed before probing; removed it. Its
  `GEN` line also divided generated notes by `gold_cells` (which counts hold tails), understating
  the note ratio; it now reports `gold_notes`/`ratio_notes` separately from the old
  notes-per-gold-cell ratio.
- Self-prefix joint-state loss divided by the sequence length instead of `COLUMNS` (~500x too
  small on the state head).
- Teacher-forced half of DAgger built without a plan profile and called with `plan_weight=0`, so
  it had no plan conditioning; it now uses the frozen head predicted plan.
- Moment matching used cell counts after the target moved to events; added event/note buffers.

### Changed

- The additive logit bias is deprecated as a level control: the struct head is saturated
  (margin ~10 vs a ~0.8 plan shift) and the bias is one-sided. The target-rate blend is a
  diagnostic only. The budget hypothesis is not adopted.
- The plan conditioning path is now a per-window embedding: `plan_proj(3 -> d_model)` is added to
  every decoder input row in the window; `apply_plan_bias` and `plan_bias_scale` were removed. Old
  v4a checkpoints load through `allow_plan_migration=True`, keeping `plan_out` and initialising the
  new projection.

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

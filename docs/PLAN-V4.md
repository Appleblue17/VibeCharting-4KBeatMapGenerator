# Plan - v4a: windowed plan profile (difficulty drift first)

Status: **implemented; debug sweep complete (2026-10-22); formal run 13260067 and audit/blind
13260069 submitted.** Background and derivations: [ISSUE-PLAN-UL.md](ISSUE-PLAN-UL.md) sections 2,
5 and 6. The unlikelihood fix (section 7) is deferred to **v4b**: its design stays recorded there,
but it is not implemented in this round.

## 1. Goal

Fix the **difficulty drift**, which is the more severe and more measurable of the two failures:

- Heat Abnormal 6.43* against a human 2.50*, with rows/bar 9.5 vs 8.0 and **cells/row 2.08 vs 1.22**;
- 30-song audit: signed star error +0.74, abs 0.95, regression slope 1.64;
- density alone explains only R2 0.62 of the star variance, so a global density knob cannot do it.

The repetition loop is **monitored as a regression guard**, not targeted: it is a separate mechanism
(state-head continuation) with a separate loss, and mixing the two would make the attribution of any
change ambiguous. The architecture-level change here is an encoder head plus a decoder conditioning
path, not a new backbone.

## 2. Scope

In scope:

- windowed **plan profile** head on the encoder, `L_plan`, and per-window decoder conditioning;
- the tooling needed to measure it (profile probe, per-window density comparison);
- a 400-step debug arm (plus a small lambda bracket), then one 3000-step formal fine-tune, the
  30-song audit and a blind round.

Out of scope:

- **unlikelihood training** (v4b, design retained in ISSUE-PLAN-UL.md section 7);
- inference-side repetition penalty or density clamp as the fix;
- RL / MIXER / MRT;
- style/mapper conditioning;
- any change to `R=48`, the BAR/POS schema, or the joint state head.

## 3. Design decisions

| decision | value | rationale |
|---|---|---|
| plan window `W` | 8 bars (~15 s at 130 BPM 4/4) | long enough to average a section, short enough to separate verse/chorus; matches the decoder self-attention radius (+-8 bars) |
| plan channels | rows/bar, cells/row, hold fraction | the three measured drivers of difficulty and style; density alone has R2 0.62 |
| normalisation | `log1p(rows)/3`, `log1p(cells)/1`, raw hold fraction | O(1) channels so one `lambda_plan` is meaningful |
| predictor | encoder head on mean-pooled memory per window | least new surface; the encoder already carries difficulty and has +-30 s range |
| decoder injection | `x += W_plan * P_hat[b // W]`, `W_plan` zero-init | preserves the v3 function at step 0, so warm start is safe |
| plan loss | Huber, `lambda_plan = 1.0` | robust to a wrong profile on a single window; the default weight, to be bracketed in debug |
| teacher plan | gold `P` for the first 300 steps, then `P_hat`; 10% plan dropout | Plan-and-Write regime; stops the decoder from ignoring audio |
| start point | fine-tune `v3.pt`, lr 1e-4 | v3 already has the right geometry; 3000 steps is ~2.5 h |

`lambda_plan` is the only new objective weight in v4a. The debug arm brackets it at 0.5 and 2.0
around the default 1.0; the formal run uses whichever is better on the profile probe and the star
slope, not on training loss.

For reference, the four parameters discussed before the run mean:

- `lambda_plan` - weight of the profile regression in `L_chart + lambda_plan * L_plan`; the main
  dial for "how hard the density budget is enforced".
- `W` - window length in bars, one 3-vector target per window; 8 bars ~ 15 s at 130 BPM, matching
  the decoder's ~8-bar self-attention reach.
- `alpha` - (v4b only) weight of the unlikelihood term.
- `min_run` - (v4b only) fire the unlikelihood only after the human repeated the previous state at
  least this many rows, so ordinary jacks are spared.

## 4. Implementation

### 4.1 Dataset (`src/vc4k/dataset.py`)

- Add `Example.plan_profile: list[list[float]] | None`, one `[3]` row per window (including the
  final partial window and silent windows, whose targets are 0/0/0).
- Add `window_profile(by_bar, first_bar, n_bars, window)` implementing ISSUE-PLAN-UL.md 6.1;
  reuse the `tokens_by_bar` output.
- Call it from `examples_for_chart` and `whole_song_example`; pass `plan_window_bars` explicitly,
  default 0 (off) so old tests and checkpoints are unchanged. Window 0 starts at the example's
  first bar, and the decoder's bar coordinate is also relative to that first BAR, so the two
  indexings agree even for a crop that starts mid-song.

### 4.2 Model (`src/vc4k/model.py`, `src/vc4k/v2/model.py`)

- `VC4KModel.__init__(plan_window_bars: int = 0)`: when > 0,
  `plan_out = Sequential(Linear(d, d//2), GELU(), Linear(d//2, 3))` and `plan_proj = Linear(3, d)`
  with **zero weight and bias**.
- `bar_token_offsets(bar_slots, conv_stride)` helper.
- `predict_plan(memory, bar_slots) -> [W,3]`: mean-pool memory over each window's token span; clip
  the tail to `memory.shape[1]` exactly as ISS-03 does; empty windows fall back to the previous
  window's value (zeros for window 0) rather than NaN.
- `_decoder_input(..., plan=None)`: after the time embedding, if `plan` is given, add
  `self.plan_proj(plan[bar_coord // W])`. `bar_coord` is already computed there; the cached path
  passes it explicitly.
- `forward(..., plan=None)`: when `plan` is None and the head exists, compute `predict_plan` from
  memory; otherwise use the supplied plan (training passes the gold/predicted mix).
- `V2Model.forward` forwards `plan`; `_generate_uncached` / `_generate_cached` compute the plan
  once from memory and pass it to every step, clamping `bar // W` to the last window.
- `generate(..., plan=None)`: optional override for diagnostics; default predicted.
- `load_state` / `warm_start_state`: plan keys are new, so they are skipped (not an error); the
  zero-init proj makes the warm start an exact no-op on the chart branch.

### 4.3 Loss (`src/vc4k/train.py`)

- `batch_loss(..., plan_weight=0.0, plan_teacher_prob=1.0, plan_dropout=0.0)`. `batch_loss` stays
  pure: `plan_teacher_prob` is computed by `train_steps` from the step number.
- Plan branch: `plan_hat = model.predict_plan(memory, bar_slots)`; `L_plan = Huber(plan_hat,
  example.plan_profile)` over windows present in both; choose gold vs predicted by
  `plan_teacher_prob` (per example, using the generator); apply plan dropout; pass the chosen plan
  to `model(...)`.
- `batch_loss` gains `return_parts=False`; when true it returns `(total, head, state, parts)`
  with `parts = {"plan": float, "windows": int}`. Existing callers unchanged.
- `train_steps` computes `plan_teacher_prob` from `plan_teacher_steps` and forwards it per
  micro-batch. `mean_loss` (validation) uses the predicted plan (`plan_teacher_prob=0`), which is
  the inference-time regime.

The unlikelihood branch is **not** added in v4a; ISSUE-PLAN-UL.md 7.2 keeps its exact interface for
v4b.

### 4.4 Trainer (`scripts/train_stage1.py`)

- New flags: `--plan-window-bars` (0 = off), `--plan-weight`, `--plan-teacher-steps` (300),
  `--plan-dropout` (0.1).
- Pass `plan_window_bars` to `build_model`; persist every new key in the checkpoint `config`;
  `--eval-only` and `--resume` read them back from the checkpoint.
- Log `plan` in the step line when non-zero.

### 4.5 Tooling

- `scripts/hpc/v3_compare.py` (already extended in the working tree with `rep25`/`rep50`): add
  `max_ident_run` (longest run of identical row-state tuples, on POS rows) so the repetition guard
  is measured even though v4a does not target it; keep the star/hand/density metrics unchanged.
- `scripts/hpc/profile_probe.py`: load a checkpoint, encode N validation charts, predict the
  profile, print per-channel Pearson r and MAE against the human profile. This is the debug gate for
  "is the plan learned?".
- `configs/v4a_plan_dbg.toml`, `configs/v4a_plan_l05.toml`, `configs/v4a_plan_l20.toml`,
  `configs/v4a_plan.toml`: fine-tunes from `v3.pt`, lr 1e-4, snapshot 250, same `--exclude-sets`
  holdout.
- `scripts/hpc/v4a_plan_dbg.sbatch`, `v4a_plan.sbatch`.

### 4.6 Tests (before any cluster job)

1. `tests/test_dataset.py`: `window_profile` on a synthetic 2-window chart with known rows,
   cells, holds, an empty bar, and a partial last window.
2. `tests/test_train.py`: plan loss falls on one overfit song when only `plan_weight` is on; the
   gold/predicted plan changes the decoder input; `return_parts` keys and window count.
3. `tests/test_v2.py`: a v2 checkpoint with `plan_window_bars=8` builds, forward runs with
   `plan=None` (predicted) and an explicit plan, cached decode equals uncached decode with the same
   plan, and zero-init `plan_proj` makes the plan a no-op before training.
4. `pytest -q` full suite; old checkpoints (no plan keys) still load with `load_state`.

## 5. Staged runs

All debug runs use the existing debug subset (limit ~300 charts, `--exclude-sets` kept); the formal
run uses the 16,400-chart corpus and the same 30-set holdout.

| stage | config | steps | partition | what it proves |
|---|---|---|---|---|
| D1 | `v4a_plan_dbg.toml` (lambda=1.0) | 400 | debug | `L_plan` falls; profile probe r > 0.4 per channel; no NaN; step time and memory within budget |
| D1b | `v4a_plan_l05.toml` / `v4a_plan_l20.toml` | 300 each | debug | the lambda bracket: probe r and star slope on 3 songs; pick the formal lambda |
| F | `v4a_plan.toml` | 3000 | long_gpu (A800) | the formal acceptance gates |

Cost estimate: v3's formal run was 10,000 steps in 8h14m (~3 s/step on A800); a 400-step debug arm
is ~20 min (the debug partition has a 30-minute cap), so the formal run goes to `long_gpu`.

## 6. Acceptance gates (formal)

Evaluate on the 30 held-out songs at difficulty-matched targets, plus Tenkai Rising and Shoujo A
(d-sweep), plus blind round 3.

1. **Difficulty (the target of v4a).** 30-song mean signed star error <= +0.3 (v3 +0.74) and mean
   abs <= 0.95 (v3 0.95); slope <= 1.3 (v3 1.64); Heat absolute error <= 1.5* (v3 3.93, generated
   6.43 vs human 2.50).
2. **Per-window density.** On the 30 songs, the generated rows/bar per 8-bar window must correlate
   with the human window profile at r >= 0.5, and the peak-window density error must be smaller than
   v3's (v3 tracks only the song mean).
3. **No regression.** Onset F1 and micro-F1 at the two eval temperatures not below the v3 endpoint
   (onset 0.8155 / 0.7958; micro-F1 0.3079 / 0.2736), and validation loss <= 0.7234 at the selected
   checkpoint.
4. **Style inside the human band.** On the matched-difficulty set, jack fraction, hold fraction and
   rows/bar sd within the human interquartile range (v3 rows/bar sd 5.21).
5. **Repetition guard (not a v4a target).** Tenkai max identical-row run not worse than v3 (96) and
   no song with a one-hand run worse than v3 (max 68.2). A change for the better is welcome but does
   not count as passing the v4a design.
6. **Blind round 3.** Preference at least as good as the v3 round-2 result; specifically Heat must
   not be heard as >= 2* harder than the human chart.

A gate failure sends the run back to a debug arm with the offending metric held fixed, exactly as
the v3 gates worked.

## 7. Risks and rollbacks

| risk | mitigation |
|---|---|
| plan head predicts the corpus mean and `L_plan` plateaus | profile probe per channel; if r < 0.3, widen the head or the window; the decoder still gets a usable mean |
| decoder leans on the plan and stops tracking audio | plan dropout 0.1 + teacher schedule; gate 3 (onset F1) catches it |
| `lambda_plan` too high, chart quality drops | D1b bracket 0.5/1.0/2.0; select on probe r + star slope, not training loss |
| v3 warm start is perturbed | zero-init `plan_proj`; unit test compares logits with and without the plan head |
| debug budget overrun | 400-step arms on the debug partition (30-min cap); formal on `long_gpu` |

Rollback: everything is behind `plan_window_bars=0`; v3 configs and checkpoints are untouched, and
the branch can ship v3 if the gates regress. The unlikelihood design is not in the tree, so there is
nothing to unwind for v4b.

## 8. Decisions (confirmed 2026-10-21)

1. v4a is plan-profile only; the unlikelihood goes to v4b. Difficulty drift is the more severe,
   more measurable, architecture-level failure.
2. Defaults are `W=8` bars and `lambda_plan=1.0`, bracketed in the debug sweep (section 10).
3. Fine-tune from `v3.pt` at lr 1e-4.

## 9. Implementation status (2026-10-21)

Landed in commit `7e7c2a7`:

- `src/vc4k/dataset.py`: `window_profile()` and `Example.plan_profile`; builders take
  `plan_window_bars`.
- `src/vc4k/model.py`: `bar_token_offsets`, `plan_out`/`plan_proj` (zero-init), `predict_plan`,
  plan injection in `_decoder_input`, plan plumbed through `forward` and both decode paths.
- `src/vc4k/v2/model.py`: plan plumbed through the banded decoder and its KV-cache path.
- `src/vc4k/train.py`: plan branch in `batch_loss` (gold/predicted schedule, dropout, Huber loss,
  `return_parts`), per-step teacher schedule in `train_steps`.
- `scripts/train_stage1.py`: the four `--plan-*` flags, config persistence, eval/resume read-back.
- `scripts/generate.py`, `scripts/diagnose_stage1.py`, `scripts/onset_compare.py`: build with the
  checkpoint's `plan_window_bars`.
- `scripts/hpc/profile_probe.py`: per-channel Pearson r / MAE of the predicted profile.
- `configs/v4a_plan*.toml`, `scripts/hpc/v4a_plan_dbg.sbatch`, `scripts/hpc/v4a_plan.sbatch`.

Verification before submission: 206 tests pass; a 3-step CPU run logs `plan` and saves the plan
tensors; a one-bar generation loads the plan checkpoint; the profile probe runs on CPU. The model is
13,722,999 parameters (+34,307 over v3, entirely the plan head and projection).


## 10. Debug sweep result (2026-10-22)

Array 13250207: five 400-step arms on the 300-chart debug subset, all from `v3.pt`; evaluation
13250218 generated three songs (1347618 d=5.66, 2347454 d=2.50, 1677199 d=5.62) per arm at the
dataset difficulty, T=1.0, seed 0. Stars are rosu_pp; `ident_run` is the longest run of identical
row-state tuples.

| arm | lambda | W | probe r rows/cells/hold | signed | abs | slope | corr | one-hand max | ident_run max |
|---|---|---|---|---|---|---|---|---|---|
| v3 baseline | - | - | - | +1.14 | 1.14 | 1.08 | 0.97 | 68.2 | 266 |
| l05 | 0.5 | 8 | .892/.663/.195 | +0.17 | 0.93 | 0.60 | 0.77 | 11.0 | 19 |
| **dbg** | **1.0** | **8** | **.897/.666/.166** | **+0.69** | **0.69** | **0.70** | **0.98** | **6.5** | **59** |
| l20 | 2.0 | 8 | .899/.666/.144 | -0.00 | 1.07 | 0.24 | 0.55 | 60.0 | 156 |
| w04 | 1.0 | 4 | .875/.697/.165 | +0.84 | 0.84 | 0.43 | 0.96 | 21.7 | 82 |
| w16 | 1.0 | 16 | .909/.815/.163 | +1.11 | 1.32 | 1.26 | 0.81 | 12.0 | 19 |

Interpretation:

- The plan is learned: rows/bar r ~0.90 and cells/row r ~0.67-0.82 at every arm, from 20 charts /
  307 windows. The **hold channel is the weak one** (r 0.14-0.20) — sparse and bursty; a v4a.1
  candidate, not a blocker.
- lambda matters at the high end: 2.0 over-constrains the decoder (slope collapses to 0.24,
  one-hand 60), while 0.5 under-constrains (hold fraction 0.30, jack 0.015).
- **W=8 is the best window**: W=4 raises rows/bar to 15.6 and one-hand to 21.7; W=16 leaves a
  high-d blow-up (1347618 generated at 8.72* against 5.66).
- lambda=1.0, W=8 wins on absolute star error (0.69 vs baseline 1.14) and slope (0.70 vs 1.08)
  with the best correlation (0.98), the lowest one-hand run (6.5), and ident_run 59 vs 266.

Caveats: three songs, 400 steps, and validation loss rose on the debug subset (0.672 -> 0.735), so
these are directional; the formal run is the test. The formal fine-tune (13260067) uses
lambda=1.0, W=8, 3000 steps, and keeps step snapshots every 500.

## 11. Formal result (2026-10-22)

Job 13260067 completed in 2h30m: 13,053 train / 3,237 val charts, val 0.7234 -> **0.7125**, peak
5.8 GiB. Final in-run diagnostics: micro-F1 0.3112 (T=0) / 0.2678 (T=1.0); onset F1 0.8123 /
**0.8158**. Profile probe on 30 held-out charts / 432 windows:

| channel | r | MAE |
|---|---|---|
| rows/bar | **0.903** | 0.101 |
| cells/row | **0.701** | 0.105 |
| hold fraction | 0.444 | 0.223 |

The hold channel improved from r≈0.17 at 400 steps to 0.44 with the full run, so it is learnable; it
is still the weakest of the three.

### 30-song audit (job 13260069, seed 0, target difficulty)

| metric | human | v3 | v4a |
|---|---|---|---|
| rows/bar | 9.39 | 9.60 | 9.60 |
| cells/row | 1.445 | 1.594 | **1.535** |
| notes | 2052 | 2052 | 1926 |
| jack | 0.023 | 0.111 | **0.046** |
| hold | 0.213 | 0.226 | 0.199 |
| density sd | 3.27 | 5.21 | **4.14** |
| one-hand max | 3.3 | 68.2 | **23.2** |
| rep25 / rep50 | .054 / .118 | .258 / .299 | **.117 / .184** |
| ident_run max | 2.9 | 266 | **84** |
| star signed / abs | - | +0.74 / 0.95 | **+0.39 / 0.83** |
| star slope | - | 1.64 | **0.95** |
| star corr | - | 0.91 | 0.79 |

### Gates

| gate | target | result |
|---|---|---|
| signed | <= +0.3 | **+0.39 - narrowly missed** |
| abs | <= 0.95 | 0.83 - pass |
| slope | <= 1.3 | 0.95 - pass |
| Heat error | <= 1.5 | 0.95 - pass |
| onset / micro-F1 | not below v3 | onset T1 +0.020, T0 -0.003; micro T0 +0.003, T1 -0.006 - flat |
| val | <= 0.7234 | 0.7125 - pass |
| style IQR | human band | jack/hold/rep inside 1 sd; ident_run mean 6.3 vs 2.9 still above |
| per-window density | r >= 0.5 | **0.537 mean, 19/29 songs >= 0.5** - marginal |
| blind round 3 | - | bundle built; awaiting playtest |

### Caveats that keep this from being a clean pass

- **One loop song got worse.** 1072867 (d=4.46) has ident_run 84 vs v3's 35, one-hand 23.2 beats
  and jack 0.55; it is the remaining repetition outlier and the v4b target. Tenkai (642016) and
  1347618 are fixed (ident_run 2 and 7, from 7 and 266).
- **Two per-song star regressions.** 1677199 (Shoujo A) 5.62 -> 3.80, with per-window r -0.27: it
  under-generates the dense sections. 434405 3.37 -> 5.83 and 1386965 4.37 -> 6.42 went the other
  way. The whole-song slope is right; individual songs can still miss by ~2*.
- **Per-window tracking is uneven.** Mean r 0.537 but only 19/29 songs reach 0.5; the plan head
  under-predicts rows/bar on average (0.660 vs 0.733).

Snapshot probe 13263745 checks whether the final 3000-step checkpoint is past a better point
(four songs, every 500-step snapshot, plus the profile probe). If an earlier snapshot is better on
1677199 without losing the calibration, the v4a checkpoint should be that one, not step 3000.


### 11.1 Re-examination (2026-10-22 evening): is the plan actually doing anything?

Two measurements change the interpretation of the audit above.

**Per-window tracking is not better than v3.** Correlating generated rows/bar with the human
rows/bar in the same 8-bar windows (`window_density.py`):

| | mean per-song r | songs r>=0.5 | mean \|rows/bar error\| |
|---|---|---|---|
| v3 | **0.571** | 20/29 | **2.086** |
| v4a | 0.537 | 19/29 | 2.327 |

The plan head predicts the human profile well (r 0.90), but the decoded charts track the human
sections no better than v3 did — if anything slightly worse. So the section-level plan is learned
but not demonstrably reaching the output.

**The residual star error is note count, not repetition.** Across the 30 songs, the v4a star error
correlates with:

| feature | r |
|---|---|
| notes ratio (v4a/human) | **+0.892** |
| cells/row diff | +0.689 |
| rep25 diff | +0.641 |
| rows/bar diff | +0.635 |
| jack diff | +0.527 |
| density_sd diff | +0.477 |
| one-hand diff | +0.150 |
| ident_run diff | +0.125 |
| hold diff | +0.075 |

The two |err|>2 songs are over-dense, not repetitive: 434405 has 1.57x the human note count and
rows/bar 15.0 vs 10.3 with one-hand 1.5 beats (human 2.5); 1386965 has 1.47x notes and cells/row
1.94 vs 1.50. So "the model is hard because it locks a hand" is not the explanation here.

**Shoujo is the mirror image**: 0.66x the human notes, cells/row 1.67 vs 2.38, jack 0.01 vs 0.28.
Its human chart is jack-heavy; v4a regresses to the corpus-mean texture and under-fills it. The
plan head's global rows/bar bias is negative (pred 0.660 vs true 0.733 normalised), so Shoujo is an
extreme of a systematic under-prediction, not a one-off.

These facts leave the plan's causal role unresolved, so two diagnostics run:

- 13265025: five plan interventions on three failing songs (`predicted`, `zero`, `mean`,
  `rolled`, `oracle`). If `rolled` and `predicted` are identical the decoder ignores the
  per-window content; if `oracle` moves rows/bar toward the human the head is the bottleneck.
- 13263745: every 500-step snapshot on the same songs, to see whether step 3000 is past the
  sweet spot.

A matched **no-plan** fine-tune from v3 (same data, steps, lr, lambda=0) is the missing control for
attributing the audit gains to the plan rather than to another 3000 steps of training.


## 12. v4a.1 A0/A1 result (2026-10-22, 200 steps)

A0 = no plan head (true control), A1 = logit-aligned bias, both 200 steps from v3 on the same
300-chart subset, evaluated on the three failure songs at T=1.0 seed 0.

**The interface is causally active.** Rolling the plan windows changes the output, unlike v4a:

| song | A1 predicted | A1 rolled | change |
|---|---|---|---|
| 1677199 | 3139 | 2788 | -11.2% |
| 434405 | 664 | 840 | +26.5% |
| 1386965 | 2647 | 2497 | -5.7% |

**But the direction is wrong on density.** A1 is uniformly sparser than A0 and the human:

| metric (3 songs) | human | A0 | A1 |
|---|---|---|---|
| notes | 2636 | 2615 | **2150** |
| rows/bar | 12.69 | 12.66 | **11.10** |
| cells/row | 1.726 | 1.689 | **1.494** |
| jack | 0.101 | 0.167 | **0.048** |
| one-hand max | 1.4 | **86.5** | **5.5** |
| ident_run max | - | **320** | **8** |
| star signed / abs | - | +0.34 / 0.97 | -0.44 / **0.92** |

Two things stand out:

- **A0 is not a neutral control at 200 steps**: it reintroduces a 320-row loop on Shoujo and an
  86.5-beat one-hand run, worse than v3 (94). A1 suppresses both (8 and 5.5), so the bias (or the
  plan loss acting on the encoder) is doing something real — but it may be doing it by making the
  chart sparser (fewer chords), not by allocating density correctly.
- **A1 under-generates**: 18% fewer notes than the human on this set, with 434405 at 664 vs 1176.
  The centred bias cannot control the song-level budget by construction, so this is either the
  decoder adapting to the bias or the plan head being low on these songs. The star errors remain
  large in both directions.

The window tracking on three songs is inconclusive (A0 mean r +0.10, A1 -0.21, but A1 is better on
two of the three songs and worse on 434405).

Diagnosis: the logit bias is the right kind of interface — it is used — but A1 alone does not fix
the allocation because it has no term tying the *realised* counts to the plan, and no song-level
budget. That is exactly what A2 (L_match + global budget) is for. The eval script was also missing
`--ours-name pred.osu` in its star call (fixed after the run), so the job printed no star table;
the numbers above were recomputed from the charts.



**The injection is effectively dead.** The plan projection stayed at the scale of its zero
initialisation: after 3000 steps, `plan_proj` has |W| sum 1.167 over 768 entries (mean |w| ~
1.5e-3) and |b| sum 0.10. The plan vector is O(1), so its additive contribution to each decoder
dimension is ~5e-3, against token/state/difficulty embeddings of O(1). Snapshot 1000 and 2000 are
the same (0.75 and 0.98), so this is not a bad final checkpoint. The head itself did learn
(`plan_out` weight norm 6.6, probe r 0.90): the decoder simply has no incentive to read a signal
the audio already provides, and a zero-initialised path that must earn its keep never did.

That explains the window-tracking null result and means the audit gains should be attributed to
the extra 3000-step fine-tune (and the plan loss acting as an encoder regulariser), not to the
conditioning. The intervention job 13265025 confirms it (section 11.2).


### 11.2 Causal intervention: the decoder ignores the plan

Job 13265025 generated three failing songs under five plan interventions (T=1.0, seed 0):

| song | predicted | mean | rolled | zero | oracle |
|---|---|---|---|---|---|
| 1677199 | 2745 | 2745 | 2745 | 2821 | 2846 |
| 434405 | 1847 | 1847 | 1847 | 1751 | 1847 |
| 1386965 | 3690 | 3690 | 3690 | 3603 | 3316 |

**predicted, mean and rolled are bit-identical** — replacing every window's plan with the global
mean, or shifting the windows by one, changes nothing. Zero (which keeps only the projection bias)
changes a few percent, and the oracle human plan changes one song's count and its ident_run
(7 -> 3). So the per-window plan is not read at all; at most a constant bias survives, and even
that is marginal.

Scale comparison from the checkpoint:

| tensor | mean abs weight | Frobenius |
|---|---|---|
| `plan_proj.weight` (256x3) | 0.00152 | 0.054 |
| `diff.weight` (difficulty) | 0.25653 | 4.84 |
| `state_proj.weight` | 0.01879 | 11.89 |
| `head_emb.weight` | 0.80955 | 450.3 |

The plan's contribution is bounded by ||W||_F * ||p|| ~ 0.064 for a typical ||p|| ~ 1.2, against a
difficulty bias of order 4.84 * d ~ 20. It is ~0.3% of the difficulty signal, and under fp16
autocast it is below the resolution of the hidden states.

Conclusion: **the plan head is trained, but the conditioning path is dead**, and the audit gains
belong to the fine-tune, not to the plan.

Why the earlier checks missed it: the gates tested the head (profile r), not the decoder (does
changing the plan change the output); the debug logs printed `plan_proj` |W| 0.60 without a scale
reference; and there was no matched no-plan fine-tune, so the audit's improvement over v3 (which
had 7,000 fewer steps on this recipe) was attributed to the plan. The missing gate was causal.





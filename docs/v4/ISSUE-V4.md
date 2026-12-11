# Issues & Solutions Record - v4

> The v4 record: plan conditioning and density. Kept separate from `ISSUE-RECORD.md` (v1-v3).
> Each entry is a self-contained problem -> evidence -> cause -> fix, written for the next
> developer and for report writing.

## Status legend

| Status | Meaning |
|---|---|
| **Fixed** | Root cause removed; a test or measurement pins it. |
| **Mitigated** | Symptom removed by a guard, root cause still open. |
| **Open** | Diagnosed with evidence; fix designed but not landed. |
| **Retracted** | An earlier conclusion was wrong; record what actually happened. |

Version status lives in [VERSIONS.md](../VERSIONS.md); this file records the issues themselves.

## Index

| ID | Area | One-line | Status |
|---|---|---|---|
| [ISS-V4-01](#iss-v4-01) | Plan | Hidden plan injection was inert: the zero-initialised projection never earned gradient | Fixed |
| [ISS-V4-02](#iss-v4-02) | Plan | Additive logit bias cannot anchor the row level: the struct head is saturated and the bias is one-sided | Open |
| [ISS-V4-03](#iss-v4-03) | Plan | Chart-level head bias: rows/bar and events/row are under-predicted by ~9% | Open |
| [ISS-V4-04](#iss-v4-04) | Training | DAgger run invalid: state loss divided by T; teacher-forced half had no plan | Fixed |
| [ISS-V4-05](#iss-v4-05) | Analysis | The v4a audit gain was attributed to the plan; it was the fine-tune | Retracted |
| [ISS-V4-06](#iss-v4-06) | Training | Self-prefix debug: CUDA generator crash; live prefix generator was missing | Fixed |
| [ISS-V4-07](#iss-v4-07) | Plan | Self-prefix debug makes the plan causal but does not solve the level | Open |
| [ISS-V4-08](#iss-v4-08) | Repetition | Pattern-level loops survive DAgger; `ident_run` misses alternating-chord cycles | Fixed (v4a15) |
| [ISS-V4-09](#iss-v4-09) | Plan | Plan head is accurate but the decoder under-uses it; plan gain fixes rows, not stars | Open |

---

<a id="iss-v4-01"></a>
## ISS-V4-01 - hidden plan injection was inert

**Symptom.** The v4a fine-tune improved the 30-song audit (stars +0.74/+0.95 -> +0.39/+0.83,
`ident_run` 266 -> 84), but the plan had no causal effect on the output.

**Evidence.** `plan_proj` stayed at its zero-initialisation scale after 3000 steps: mean |w|
1.5e-3, |W|_F 0.054, against difficulty 0.257 and state projection 0.019. On three failing songs,
`predicted`, `mean` (global mean plan) and `rolled` (windows shifted by one) were **bit-identical**;
`zero` and `oracle` changed only a few percent. Job 13265025.

**Root cause.** The projection was zero-initialised while the decoder was already trained; the
audio and the human prefix already supply the density information, so a zero path that must earn
its keep never did. The plan vector contribution (~0.06) was ~0.3% of the difficulty bias (~20).

**Resolution.** Hidden injection removed; the logit path replaced it. The v4a audit gain is
attributed to the extra fine-tune (ISS-V4-05). Files: `src/vc4k/model.py`, `src/vc4k/train.py`.

---

<a id="iss-v4-02"></a>
## ISS-V4-02 - additive logit bias cannot anchor the row level

**Symptom.** The logit bias is causally active (rolling the plan changes the output by 5-26%),
but it makes charts sparser and cannot set the absolute row rate.

**Evidence.** v4a.1 A0/A1, 200 steps, three songs: A1 notes 2150 vs 2636 human, rows/bar 11.10 vs
12.69, cells/row 1.494 vs 1.726, stars -0.44/+0.92. The no-plan A0 control was not neutral (a
320-row loop and an 86.5-beat one-hand run). Teacher-forced margins on the v3 decoder: about +10
at POS rows and -5 to -8 at BAR steps, while the plan shift at scale 1 is about 0.8; it flips
0.1-0.5% of decisions. A positive shift never turns POS into BAR (0.00% at every scale), so the
bias is one-sided. The scale needed to move rows by the same amount differed by ~5x between two
songs. `plan_bias_scale` stayed at 1.0: the gradient through a saturated softmax is `p(1-p)`.

**Root cause.** A window statistic was added as a constant to a local stopping-time classifier. The
statistic should enter as a parameter of the stopping-time distribution, not as a logit offset.

**Resolution.** Open. The interface is not adopted as a level controller. The clean experiment is
a joint training of v3 + plan head with one simple conditioning path, measured for causality and
level before any new mechanism. The 200-step A1 sparsity result is directional, not final.
Files: `src/vc4k/model.py`, `src/vc4k/train.py`.

---

<a id="iss-v4-03"></a>
## ISS-V4-03 - chart-level head bias

**Symptom.** The per-window profile can look good while the chart-level density is low.

**Evidence.** Head-only calibration on frozen v3 features (v4a.4): rows/bar error **8.9%**,
events/row error **9.6%**, window r **0.831 / 0.737**. The notes/row variant (tap + hold-head) was
worse (14.6%, product 10%) and was dropped. Song 1677199 is 21% low on events. The chart-level
loss moved the old 22% rows bias to 8.9%; the remainder is the current limit.

**Root cause.** A small MLP on pooled encoder features; the absolute level is not fully
identifiable from 8-bar averages, and the chart-level loss does not dominate the window Huber.

**Resolution.** Open. The events target and the chart-level loss are kept. Once the decoder
follows the plan, the head error becomes the density error, so improving this is the next lever.
Files: `src/vc4k/dataset.py`, `src/vc4k/train.py`, `configs/v4a4_planlevel_events.toml`.

---

<a id="iss-v4-04"></a>
## ISS-V4-04 - DAgger run invalid: two code bugs

**Symptom.** The first self-prefix run under-generated and the learned bias scale did not move;
the numbers could not be used to judge the absolute plan.

**Evidence.** Two defects. (1) The self-prefix joint-state CE was divided by the sequence length
instead of `COLUMNS`; for a 1-D label vector `labels_s.shape[-1]` is T, so the state term was
~500x too small. (2) The teacher-forced half built examples without `plan_window_bars` and called
`batch_loss` with `plan_weight=0`, so half the micro-batches had no plan at all, while generation
always applies one.

**Root cause.** A copy of the joint-CE divisor from a 2-D target did not survive the 1-D mask, and
the DAgger branch reused the plain trainer without the plan flags.

**Resolution.** Fixed: helpers moved to `src/vc4k/selfprefix.py`; divisor is `COLUMNS`; the
teacher-forced half uses the frozen head predicted plan; tests pin the state gradient and the cut.
**The run itself is discarded** - it is not evidence about the plan. Files:
`src/vc4k/selfprefix.py`, `scripts/hpc/train_self_prefix.py`, `tests/test_plan.py`.

---

<a id="iss-v4-05"></a>
## ISS-V4-05 - v4a audit gain misattributed to the plan

**Symptom.** The v4a formal run was reported as evidence that the plan improves stars and loops.

**Evidence.** The plan path was inert (ISS-V4-01); `predicted`, `mean` and `rolled` were
bit-identical. The 30-song gain is consistent with another 3000 fine-tune steps and the plan loss
acting as an encoder regulariser.

**Root cause.** The gates checked the head (profile r), not the decoder (does changing the plan
change the output); there was no matched no-plan fine-tune.

**Resolution.** Retracted. The causal gate (predicted vs rolled vs zero vs oracle) is now required
before any plan claim. Files: `docs/EVALUATION.md`, `docs/PLAN.md`.

---

<a id="iss-v4-06"></a>
## ISS-V4-06 - self-prefix debug crashed before its first step

**Symptom.** Debug job 13335500 failed in the first `batch_loss` call (job 13335536 later ran the
same steps successfully). Separately, the live `scripts/hpc/gen_prefix.py` was missing: only the
archived copy existed, and it passed the removed `plan_inject` argument to `build_model`.

**Evidence.** `RuntimeError: Expected a 'cpu' device type for generator but found 'cuda'` at
`batch_loss`'s plan teacher-forcing draw. `train_self_prefix.py` created
`torch.Generator(device=device)`, while `batch_loss` calls `torch.rand(1, generator=generator)` on
CPU. The archived prefix generator also no longer matched the current `build_model` signature.

**Root cause.** The self-prefix script used a device-specific generator for a scalar probability
draw; the v4 cleanup moved the prefix generator to `archive/` without restoring a current version.

**Resolution.** Fixed: the generator is CPU-backed with a comment on the reason; the current
prefix generator is live again and accepts `--songs` so a debug run does not scan 16,400 folders.
The plan path also no longer depends on `time_embed` (see ISS-V4-07). Tests: 225 pass.
Files: `scripts/hpc/train_self_prefix.py`, `scripts/hpc/gen_prefix.py`, `src/vc4k/model.py`,
`tests/test_plan.py`.

---

<a id="iss-v4-07"></a>
## ISS-V4-07 - self-prefix debug: causal path, unresolved level

**Symptom.** The base v4a.4 plan bias is causally active but produces badly calibrated charts; 40
steps of self-prefix training make the path causal and fix holds, but a high-difficulty song is
under-generated.

**Evidence.** Job 13335536, six training songs, 40 steps, two held-out songs. Plan head on four
held-out songs: rows/bar 7.1%, events/row 10.5% (window r 0.797/0.695), consistent with v4a.4. The
frozen v4a.4 decoder with `plan_bias_scale=1` produced hold fraction **0.916** on the two-song
audit, stars +1.48 signed, and 4020 objects on 1677199 (the zero-plan control reproduced v3 exactly).
After the 40-step fine-tune, predicted and zero plans differ (3122 vs 1535; 1072 vs 249 objects),
hold drops to 0.027, and 434405 matches its target (3.37). But 1677199 falls to 3.77 stars
(target 5.62), cells/row 1.447 vs target 1.839, and `plan_bias_scale` moved by <0.2%.
`plan_gain_probe` mean produced/target 0.994 but slope 0.087 and r 0.561: the mean is right, the
window allocation is not.

**Root cause.** The base decoder was never trained with the plan, so the scale-1 absolute bias is an
untrained intervention; the state/rows channels are not calibrated and the hold channel saturates.
The self-prefix CE then teaches the decoder to use the plan, but it does not directly enforce the
event level, and the plan head's worst-song event error (1677199 is ~21% low) becomes the output
error. This is directional evidence from two songs, not a model verdict.

**Resolution.** Open. The match term was added (`plan_match_loss` in the self-prefix and teacher
halves) and tested in four 40-step arms, then in a 300-step/20-song run with a 10x lower LR for the
encoder/head (`--slow-lr 1e-5`). The longer run kept the head calibrated (rows 11.5%, events 12.6%),
cut the v3 star error to -0.57 signed / 0.68 abs, and fixed loops and one-hand runs, but it
**under-generates**: rows/bar 8.43 vs 10.04 and notes 1722 vs 2056; plan gain .832 and predicted
vs zero differs only weakly. Two confounds remain explicit: the original freeze missed
`diff.*`/`bar_pos.*` (fixed), and expected-probability matching does not guarantee sampled rows at
T=1.0. An oracle-plan diagnostic (`13337776`) then ruled out the head as the main remaining bottleneck:
even with the human plan supplied, 2170099 produced 3.46 rows/bar (human 9.13), 434405 7.80
(human 10.30), and 1677199 fixed rows (14.58) but not cells (1.75 vs human 2.38). The decoder
cannot realise the supplied plan on these songs. The match loss itself is corrected before that step: it is masked to the
continuation and both halves now target the conditioning plan; tests 227 pass. The plan embedding
was then implemented and run for 300 steps (`13338837`): the logit bias is gone and a projected
window vector enters the decoder input. Star abs improved slightly (-0.62 vs 0.68 for the logit
run), and 434405 rows improved (8.08), but 2170099 stayed at 3.37 rows in predicted, zero **and**
oracle, and 1677199 cells stayed 1.77 vs human 2.38. The interface alone has not solved the level. The teacher-forced control then localized the
failure: `count_probe` on 2170099 gives E[rows]=227.5 vs 219 gold (1.039), while generation has 91
notes vs 278; 1677199 and 434405 are 0.999/1.001 teacher-forced. The model is locally calibrated and
drifts on its own prefix (exposure bias).

The 3000-step iterative DAgger run (`13339369`, prefixes from the current v4a8 policy) largely
fixed that drift: star signed/abs +0.08/0.53 vs v3 +0.72/0.80; 2170099 1.95 vs 2.14 (243 notes vs
91); rows 9.70, cells 1.58. It is now data-limited rather than under-trained: training loss 0.0018
on 20 songs, 1677199 still 4.02 vs 5.62 (teacher-forced cell ratio 0.851), and holds are 0.078 vs
0.184. The plan head's event channel drifted over 3000 steps (13.1% mean; 2170099 -33%). Next:
more training songs and another current-policy round, with event/state calibration; not another
interface change. Do not use `v4a5_dbg.pt`, `v4a6*`, `v4a7_match_long.pt`, `v4a8_embed.pt`, or
`v4a9_embed_iter2.pt` as a generator. Files: `scripts/hpc/train_self_prefix.py`,
`scripts/hpc/selfsp_long.sbatch`, `scripts/hpc/plan_oracle_probe.sbatch`, `docs/EVALUATION.md`.

The formal 8000-step full-corpus run (`13342212`) then completed the scaling test: 16,290 teacher
charts plus 1k current-policy prefixes. On the 30-song set it improves v3 from star +0.74/0.95
(slope 1.64) to **+0.56/0.78 (slope 1.33)**, but does not pass the gate. The aggregate is now an
**over-generation** of 10.8% notes (57,486 vs 51,878 human), not the earlier apparent
under-generation; `count_probe`'s `GEN` denominator was `gold_cells`, which includes hold tails
(fixed to report `gold_notes`/`ratio_notes`). The teacher-forced row/cell ratios are 0.998/0.999 and
the plan head is calibrated (rows +0.6%, cells -0.6%, window r 0.884), so the residual is
within-song realisation: 1347618 generates 10.89 rows/bar under a 14.13 plan and 2.32 cells/row vs
1.49 human; 2163301 generates 16.61 rows/bar under a 10.16 plan; 1386965 generates 2.19 cells/row
and 0.344 jack. On the old 8-song subset the formal model regresses to +0.81/1.04 (v4a9 was
+0.08/0.53), so the directional result did not generalise. The plan embedding remains the chosen
interface, but `v4a10_embed_formal.pt` is **not a gate-passing final generator**. Next: fix the
decoder's within-window row/cell conditioning (and the hold channel), then a second DAgger round
from v4a10; more global density training alone will not close the 1347618/2163301 gaps.

A three-song oracle / plan-strength check (`13351589`) confirmed the split. Oracle fixes the rows
on 1347618 (10.89→14.11) and 2163301 (16.61→8.95), and scaling `plan_proj` x4 fixes 2163301 rows
(9.77), so the trained projection is too weak for rows. But oracle does not fix the texture:
1347618 cells rise to 2.42 and star to 9.61; 1386965 cells fall to 1.83 but star is still 6.64.
Fixing rows alone cannot meet the star gate; the cell/state/jack path needs its own calibration.

The loop-aware full-corpus run (`13355888`, v4a15) is the current best difficulty result: 30-song
star +0.53/0.69, slope 1.05, 0/30 pattern warnings; Tenkai 4.82, 1347618 6.09, 2019520 8.37,
1677199 4.42, 2170099 2.72. The signed +0.53 bias remains (2163301 +2.18, 1386965 +1.79) and the
plan path is still weak (predicted/zero tracking 1.055/1.050), so ISS-V4-07 stays open; v4a15 is
the closest candidate.

<a id="iss-v4-08"></a>
## ISS-V4-08 - pattern-level loops are invisible to the current audit

**Symptom.** Tenkai Rising (642016) repeats a two-chord hand alternation far longer than the human
chart. The old `ident_run`/`rep25` metrics called it clean because the rows are not identical and
the cycle never repeats the same column in adjacent rows.

**Evidence.** The cycle is **`[0,1]` ↔ `[2,3]`**, 65 occurrences of the same 16-row n-gram, bars
42–64, with a union coverage of 158 rows (10.5%) and a span of 343 rows. Human and generated
density in that section are
nearly identical (14.43 vs 14.96 rows/bar; 1.76 vs 1.89 cells/row), so the loop is not forced by
the note count. Across 30 songs the most frequent 16-row n-gram is: human median 2/p90 5/max 25,
v3 median 1/p90 27/max 497, v4a10 median 1/p90 24/max 66. A 1,000-chart training sample is
median 2/p90 4/p99 17/max 41 with 6/1000 >=20; long loops are rare but present in the data.

Controlled probes (`13351858`, seed 0 unless noted): baseline 65 loops, seed 1 39, seed 2 2,
T=0.8 394, T=1.2 1, top-k 50 65, plan zero 1, plan oracle 2, role-joint 2, no-cache 65,
no-logit-adjust 65, struct-bias −0.3 47. No-cache/no-logit/top-k produce identical note sequences,
so this is not a cache, weight-adjustment, or long-tail sampling bug. It is a sharp, seed-dependent mode of the
decoder; higher temperature breaks it but costs star error.

**Root cause.** The plan asks for 15.0–15.8 rows/bar and 1.55–1.65 cells/row in bars 40–63, then
drops to 10.18/1.37 in bars 64–71. The loop runs bars 42–64 and ends when the plan drops. The
decoder meets the row target with a low-entropy two-chord template (14.96 rows/bar, 1.89 cells/row);
the plan has no texture/diversity channel, and the match loss only constrains counts. The model has
seen `[0,1]`/`[2,3]` loops in ~1% of training charts, so the motif is in the data, but its 65
occurrences exceed the sampled training max (41). This is mode collapse plus missing texture
control, not a global increase in repetition.

**Why DAgger missed it.** `self_pair` cuts at 50% or 75% and masks everything before the cut.
Tenkai has 134 bars, so cuts land at bars 67 or 100; the loop at bars 42–64 is entirely inside the
masked prefix. DAgger trains recovery after the cut, not prevention before it, and uses only one
prefix/two cut fractions per song. The formal model still reduces v3's worst loops (max 497→66),
but the tail remains.

**Resolution.** Fixed in the formal loop-aware run `13355888` (v4a15): 0/30 pattern warnings,
Tenkai/1347618/2019520/1677199 top-16 count 1, and the 30-song star abs/slope improved to 0.69/1.05.
The implementation remains as described below; the open difficulty item is ISS-V4-07, not this
repetition gate. The original implementation notes follow.

**Implementation.** Implemented. `src/vc4k/repetition.py` provides the rhythm-aware top-k
count/coverage/repeat-coverage and loop-cut discovery; `audit_compare.py` prints human/base/ours
pattern warnings; `self_pair` accepts explicit cuts and generated-continuation negatives;
`train_self_prefix.py` now samples random plus loop cuts (`--self-cuts`) and supports a
`--repeat-weight` contrastive human-vs-loop loss. The 50/75%-only cuts and missing repetition loss
were the v4a10-run gaps.

A 400-step/20-song debug (`13354856`) was positive: loop-aware cuts alone take Tenkai 65→7 and
1347618 66→9; adding contrast 0.2 takes them to 1/2. The 20-song weight sweep (`13355379`) was
non-monotonic, and a 113-song 400-step contrast run (`13355548`) left 1347618 looping. A
**1000-step/113-song contrast run** (`13355624`) removed both loops (Tenkai 65→4, 1347618 66→3)
with Tenkai at 4.53; a held-out check (`13355752`) still shows star drift (2019520 10.02, 2170099
3.06). Still open: full-corpus DAgger with the selected settings, the 30-song audit, and a
decode-time repetition penalty diagnostic. Do not use global temperature scaling as the fix. Files:
`src/vc4k/repetition.py`, `src/vc4k/selfprefix.py`,
`scripts/hpc/train_self_prefix.py`, `scripts/hpc/audit_compare.py`,
`scripts/generate.py` (`--no-cache` diagnostic), [EVALUATION.md](EVALUATION.md).

<a id="iss-v4-09"></a>
## ISS-V4-09 - the plan is accurate but under-used

**Problem.** The v4a15 plan head predicts the human profile well, yet generated charts still
over-produce rows: predicted/zero plan tracking was 1.055/1.050. The detached output-plan match
loss was already active at weight 0.5, so a missing loss term was not the explanation.

**Evidence (job `13369507`).** `--plan-gain` scales the projected plan without changing weights,
on three worst songs at seed 0:

| gain | produced/plan | slope | intercept |
| ---: | ---: | ---: | ---: |
| 0 | 1.177 | 1.309 | −1.54 |
| 1 | 1.169 | 0.662 | 5.92 |
| 2 | **1.006** | **0.845** | **1.88** |
| 4 | 0.916 | 0.849 | 0.78 |

Gain 2 corrects the aggregate row over-production and roughly halves the intercept, but stars do
not follow: 2163301 5.93→5.97, 1386965 6.16→6.23, 1677199 5.57→5.52. Gain 4 starts under-producing
rows. The remaining star error is cells/texture (the Shoujo A chord wall and fast same-column runs),
not the plan scalar.

**Cause.** The decoder can satisfy the match term near the plan mean without moving; the plan
head is not the learner that needs to change. The match target must stay detached, otherwise the
head can co-adapt to a decoder that ignores it.

**Next.** Train a short decoder-side fine-tune with gain 2 and the expected-count consistency term.
If that still does not move rows, change the interface (FiLM or a plan token), not the number of
channels. Do not add texture channels until the decoder follows the existing plan. Files:
`src/vc4k/model.py` (`plan_gain`), `src/vc4k/train.py`, `src/vc4k/selfprefix.py`,
`scripts/generate.py`, `scripts/hpc/train_self_prefix.py`,
[EVALUATION.md](EVALUATION.md), [PLAN.md](PLAN.md) section 4c.

---

<a id="iss-v4-10"></a>
## ISS-V4-10 - contrast coverage, human-aligned runs, and the step-300 check

**Problem.** v4a20 (900-step plan-free fine-tune on 150 hard prefixes) still had a repetition
tail, and it was unclear whether the 900 steps were overfitting.

**Evidence.** On the 15-song set, three seeds give star **+0.32 / 0.78**, slope **1.19**,
`ident_run` max **20.7**, 4.3/15 songs at ≥8 (human 1/15), but hold **0.062** vs human 0.242.
The step-300 checkpoint of the same run is worse: star +0.78 / 0.98, slope 1.58, `ident_run` max
56, notes 3528 vs 2787. So the 900-step checkpoint is the better one; the ident tail is not
"trained too long."

**Pool measurement.** The old 150-song pool had only **52 songs with a before/inside cut** (98
songs contributed no contrast), **588** unique before+inside pairs, and a very skewed distribution
(31 songs at 1 before/5 inside; one song at 10/46). Listening to the human ident-run charts showed
that most long human runs are not evenly spaced and are music-induced. The target is therefore not
"no identical rows" but "not much longer / more mechanical than the human chart."

**Fix (implemented, not yet trained).** `loop_cut_rows` now has an `entry` cut after the first
row of an identical run when the human breaks immediately, and cuts before/at/shortly after the
human break (approach and recovery). The trainer passes the human rows and restricts contrast to
**before + entry + inside**; `after` and random cuts remain CE-only. Sampling is uniform over the
combined contrast pool, not category-weighted. A dry-run on the old 150 songs gives **99 before /
83 entry / 517 inside = 697 unique contrast pairs** (74% inside, 86% including entry), up from 588,
and 1,990 total candidate cuts.

**Next.** A 600-step run on a 400-song pool (150 replay + 250 new census, 3 seeds), teacher limit
1,500, checkpoints at 150/300/450/600. Gates: relative `ident_run` vs the same-song human, star
signed ≤ +0.3, abs ≤ 0.95, slope ≤ 1.3, hold ≥ 0.15. The final pool has **400 songs**, **112 with
contrast cuts**, and **2,432 unique before/entry/inside pairs** (350 / 289 / 1,798; 5,914 total
cuts). Files: `src/vc4k/repetition.py`, `scripts/hpc/train_self_prefix.py`,
`scripts/hpc/selfsp_census250.sbatch`, `scripts/hpc/selfsp_train_next.sbatch`.


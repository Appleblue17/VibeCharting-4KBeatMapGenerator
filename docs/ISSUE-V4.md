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

Version status lives in [VERSIONS.md](VERSIONS.md); this file records the issues themselves.

## Index

| ID | Area | One-line | Status |
|---|---|---|---|
| [ISS-V4-01](#iss-v4-01) | Plan | Hidden plan injection was inert: the zero-initialised projection never earned gradient | Fixed |
| [ISS-V4-02](#iss-v4-02) | Plan | Additive logit bias cannot anchor the row level: the struct head is saturated and the bias is one-sided | Open |
| [ISS-V4-03](#iss-v4-03) | Plan | Chart-level head bias: rows/bar and events/row are under-predicted by ~9% | Open |
| [ISS-V4-04](#iss-v4-04) | Training | DAgger run invalid: state loss divided by T; teacher-forced half had no plan | Fixed |
| [ISS-V4-05](#iss-v4-05) | Analysis | The v4a audit gain was attributed to the plan; it was the fine-tune | Retracted |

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


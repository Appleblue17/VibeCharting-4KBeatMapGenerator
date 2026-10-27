# Evaluation

All numbers are on the fixed 30-song held-out set, difficulty-matched, T=1.0, seed 0, whole-song
generation with the hold guard. `v3` is `v3.pt`; `v4a` is the 3000-step plan-head fine-tune from
v3 (hidden injection; later found dead, see [ISSUE-V4.md](ISSUE-V4.md)).

## 30-song audit

| metric | human | v3 | v4a formal |
| --- | --- | --- | --- |
| rows/bar | 9.39 | 9.60 | 9.60 |
| cells/row | 1.445 | 1.594 | 1.535 |
| notes | 2052 | 2052 | 1926 |
| jack | 0.023 | 0.111 | 0.046 |
| hold | 0.213 | 0.226 | 0.199 |
| density sd | 3.27 | 5.21 | 4.14 |
| one-hand max | 3.3 | 68.2 | 23.2 |
| rep25 / rep50 | .054 / .118 | .258 / .299 | .117 / .184 |
| ident_run max | 2.9 | 266 | 84 |
| star signed / abs | - | +0.74 / 0.95 | +0.39 / 0.83 |
| star slope | - | 1.64 | 0.95 |
| star corr | - | 0.91 | 0.79 |

Caveat: the v4a gain is **not** attributable to the plan. The hidden projection stayed at its
zero-initialisation scale and the decoder output was bit-identical under predicted/mean/rolled
plans. The gain belongs to the extra 3000-step fine-tune (and the plan loss acting as an encoder
regulariser).

## Plan head (v4a.4 events, frozen v3 features)

| channel | chart-level error | window r |
| --- | --- | --- |
| rows/bar | 8.9% | 0.831 |
| events/row (tap + head + tail) | 9.6% | 0.737 |

The notes/row variant (tap + head) was worse (14.6%) and was dropped. The largest remaining song
error is 1677199 (events 21% low).

## Plan conditioning diagnostics

- **Hidden injection (v4a)**: dead. `plan_proj` mean |w| 1.5e-3; predicted = mean = rolled,
  bit-identical.
- **Additive logit bias (v4a.1)**: causally active (rolling changed outputs 5-26%) but uniformly
  sparser (notes 2150 vs 2636 human; stars -0.44/+0.92).
- **Margin measurement**: BAR/POS margin ~10 vs a plan shift of ~0.8; flips 0.1-0.5% of decisions;
  one-sided; required scale varies ~5x between songs.

## DAgger

The first run is **invalid** and no numbers from it are reported: the state loss was divided by the
sequence length instead of `COLUMNS`, and the teacher-forced half had no plan. Both are fixed
([ISS-V4-04](ISSUE-V4.md)); the run must be repeated before it is used as evidence.

## Self-prefix debug (2026-10-26, directional)

Six training songs, 40 decoder steps, two held-out songs; job `13335536`. This is a smoke test of
the current code, not a model. The plan head on four held-out songs is rows 7.1%, events 10.5%,
window r 0.797/0.695.

| two-song mean | target | v3 / zero plan | v4a.4 predicted | 40-step self-prefix predicted |
| --- | --- | --- | --- | --- |
| notes | 2678 | 3014 | 3137 | 2097 |
| rows/bar | 12.59 | 11.79 | 11.16 | 12.45 |
| cells/row | 1.84 | 2.00 | 2.57 | 1.45 |
| hold | 0.029 | 0.030 | **0.916** | 0.027 |
| star signed | - | +0.46 | +1.48 | -0.93 |

The base v4a.4 bias is causally active (`predicted != zero`) but the hold channel saturates: the
frozen decoder was never trained with it. After 40 steps the plan path is clearly causal and holds
are fixed, but 1677199 is under-generated (3.77 vs 5.62 stars; cells/row 1.45 vs 1.84), while 434405
matches (3.37). `plan_gain_probe` mean produced/target 0.994, slope 0.087, r 0.561: the level mean is
right, the per-window allocation is not. Treat these numbers as a bug signal, not a result.

## Plan-match debug (2026-10-26, directional)

Six training songs, 40 steps, two held-out songs. Only `plan_match_loss` was added; the arms differ
in whether the encoder/head are frozen and whether the head's chart-level loss is on. The target
is the predicted plan in the self-prefix half and the gold profile in the teacher-forced half.

| arm | job | rows/bar | cells/row | hold | star signed | plan gain mean / r |
| --- | --- | --- | --- | --- | --- | --- |
| target | - | 12.59 | 1.84 | 0.029 | - | - |
| v3 / zero plan | - | 11.79 | 2.00 | 0.030 | +0.46 | - |
| frozen, no match | `13335536` | 12.45 | 1.45 | 0.027 | -0.93 | 0.994 / 0.561 |
| unfrozen, match | `13335731` | 8.94 | 1.60 | 0.005 | -1.05 | 0.747 / -0.013 |
| unfrozen, match + plan-head chart-level | `13335757` | 13.36 | 1.41 | 0.014 | **-0.65** | 1.025 / 0.617 |
| frozen, match (partial freeze) | `13335770` | 9.25 | 1.53 | 0.038 | -1.05 | 0.762 / 0.244 |
| true frozen, match | `13335779` | 11.68 | 1.34 | 0.057 | -1.10 | 0.947 / 0.386 |

The match term alone does not solve the level in this short run. The unfrozen-without-plan-head-level
row is an ablation, not the proposed recipe: a trainable head must keep its chart-level loss. The
best arm is unfrozen + plan-head chart-level, but the head drifts rows/bar by 22–24%
(14.67→10.24, 9.10→7.65) and 1677199 is still 4.30 vs 5.62. With a true freeze the head stays at
14.67/9.10, but the chart is still under-generated and the star error is -1.10. Two confounds are
now explicit: (1) a 6-song 40-step fine-tune moves the head even at lr 1e-4, so “frozen” must
include `diff.*` and `bar_pos.*`, not just `enc.*`/`stem.*`; (2) matching expected probabilities is
not the same as matching sampled rows at T=1.0. These numbers are a bug signal, not a design verdict.

## 300-step self-prefix + match (2026-10-26, directional)

Job `13335907`, 20 training songs, 300 steps, 8 held-out songs. All parameters train, but the
encoder/head use lr 1e-5 (`--slow-lr`) and the decoder 1e-4; match 0.5; plan-head chart-level 1.0.
This is the corrected version of the 40-step arm.

| 8-song mean | human / target | v3 base | 300-step predicted | 300-step zero plan |
| --- | --- | --- | --- | --- |
| notes | 2056 | 2199 | 1722 | 1413 |
| rows/bar | 10.04 | 9.77 | 8.43 | 8.07 |
| cells/row | 1.59 | 1.71 | 1.42 | 1.31 |
| hold | 0.184 | 0.187 | 0.084 | 0.045 |
| density sd | 3.20 | 5.69 | 2.97 | 2.76 |
| one-hand | 2.13 | 7.53 | 3.78 | 8.25 |
| ident_run | 3.38 | 23.0 | 3.25 | 15.25 |
| star signed / abs | - | +0.72 / 0.80 | **-0.57 / 0.68** | -0.73 / 0.76 |
| star slope / corr | - | 1.20 / 0.83 | **0.88 / 0.84** | 0.72 / 0.78 |

The slow LR kept the head near its calibration: on the 8 held-out songs rows/bar error 11.5%,
events/row 12.6%, window r 0.826/0.669 (1677199 events still -27%). The decoder improves the star
error, loops (`ident_run` 3.25 vs human 3.38), one-hand runs, and density sd over v3, but it
**under-generates**: rows/bar 8.43 vs 10.04, notes 1722 vs 2056, cells/row 1.42 vs 1.59. `ident_run`
only measures identical adjacent rows; pattern-level loops are a separate failure, documented below.
The plan path is causal but weak: predicted vs zero changes rows 8.43→8.07 and notes 1722→1413;
`plan_gain_probe` mean produced/target 0.832, slope 0.384, r 0.657. 1677199 is 4.04 vs 5.62 and
2170099 is 0.89 vs 2.14; 1386965 is 4.81 vs 4.37. This is directional evidence, not a gate pass.

Per-song decomposition separates the two failure modes:

| song | plan rows/bar | generated rows/bar | plan events/row | generated cells/row |
| --- | --- | --- | --- | --- |
| 1677199 | 14.02 | 13.51 | 1.74 (human 2.38) | 1.75 |
| 2170099 | 10.48 | **3.37** | 1.01 | 1.00 |
| 434405 | 9.54 | **5.80** | 1.41 | 1.45 |

On 2170099 and 434405 the decoder realises events/row almost exactly, but produces far fewer rows
than the plan; the dominant gap is **row realisation**. On 1677199 the decoder realises the plan
(rows and cells) but the head's event channel is 27% low, so there the **head prediction** is the
cause. The next diagnostic is an oracle-plan generation: if it still under-produces rows, the
decoder/sampling is the bottleneck; if it fixes rows, the head is.

### Oracle-plan diagnostic (job `13337776`)

The same checkpoint with `--plan-mode oracle` (the human plan supplied directly):

| song | human rows/bar | predicted | oracle | human cells/row | predicted | oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1677199 | 14.88 | 13.51 | **14.58** | 2.38 | 1.75 | **1.75** |
| 2170099 | 9.13 | 3.37 | **3.46** | 1.27 | 1.00 | **1.00** |
| 434405 | 10.30 | 5.80 | **7.80** | 1.30 | 1.45 | **1.39** |

The oracle fixes 1677199's rows but not its cells; it barely moves 2170099 (3.46 rows) and only
partially moves 434405. The decoder cannot realise a supplied human plan on these songs. The
bottleneck is the row/cell conditioning and sampling path, not the plan head alone; a match-weight
sweep or a larger formal run is premature until that path is changed.

## Plan-embedding short run (job `13338837`, directional)

The logit bias is removed: `plan_proj(3 -> 256)` is added to every decoder input row in the
window. Old v4a.4 `plan_out` was loaded through `allow_plan_migration=True`; the 300-step run used
the same 20 prefixes, 8 held-out, match 0.5, plan-head chart-level 1.0, encoder/head lr 1e-5.

| 8-song mean | human / target | v3 | v4a.7 logit (300) | v4a.8 embedding (300) |
| --- | ---: | ---: | ---: | ---: |
| notes | 2056 | 2199 | 1722 | 1743 |
| rows/bar | 10.04 | 9.77 | 8.43 | 8.52 |
| cells/row | 1.59 | 1.71 | 1.42 | 1.43 |
| hold | 0.184 | 0.187 | 0.084 | 0.072 |
| density sd | 3.20 | 5.69 | 2.97 | 3.05 |
| one-hand | 2.13 | 7.53 | 3.78 | 2.71 |
| ident_run | 3.38 | 23.0 | 3.25 | 3.88 |
| star signed / abs | - | +0.72 / 0.80 | -0.57 / 0.68 | **-0.57 / 0.62** |
| star slope / corr | - | 1.20 / 0.83 | 0.88 / 0.84 | 0.89 / 0.87 |

The embedding is directionally slightly better on star abs/corr and one-hand, but the level is still
low. Predicted vs zero is small (rows 8.52 vs 8.58; notes 1743 vs 1707), and `plan_gain_probe`
is .835/.717, essentially the same as the logit run. On the three diagnostic songs:

| song | human rows/bar | predicted | zero | oracle | human cells/row | predicted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1677199 | 14.88 | 14.42 | 14.70 | 14.99 | 2.38 | 1.77 |
| 2170099 | 9.13 | 3.37 | 3.37 | 3.37 | 1.27 | 1.00 |
| 434405 | 10.30 | 8.08 | 7.98 | 8.08 | 1.30 | 1.30 |

The embedding improves 434405/1677199 rows, but 2170099 is identical in all three modes and oracle
still cannot move it. The hard limit is now clearly the decoder/state/training path, not the plan
head or the old logit interface alone. This is a short, directional run, not a gate pass.

### Teacher-forced vs generated (v4a8 checkpoint)

`count_probe.py` gives the missing control: the expected row count under the human prefix is close
to gold on all three songs, while the generated chart collapses.

| song | gold rows | teacher-forced E[rows] | ratio | generated notes | gold notes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1677199 | 1756 | 1753.4 | 0.999 | 3239 | 4180 |
| 434405 | 915 | 916.0 | 1.001 | 925 | 1176 |
| 2170099 | 219 | 227.5 | **1.039** | **91** | 278 |

The mean teacher-forced row ratio is 1.002. Across the 8-song set, generated notes are **1743 vs
2056 human (0.848)**; the older 0.746 figure divided notes by `gold_cells`, which also counts hold
tails. On these three songs the generated/gold-note ratio is 4255/5634 (0.755). This is still
**exposure bias**: the model is locally calibrated but loses notes on its own generated prefix,
and 2170099 collapses from 278 human notes to 91. On 1677199 the cell ratio is 0.888 even
teacher-forced, so the state/event path also has a smaller ceiling; it is not the dominant reason
for 2170099.

The 300-step self-prefix run used prefixes from the old v4a7 policy, one round, 20 songs. That is
not enough to remove the drift. The next experiment is iterative DAgger with prefixes from the
current policy and a longer run, not another plan-path change.

## Iterative DAgger, 3000 steps (job `13339369`, directional)

Prefixes were regenerated with the **current v4a8 embedding policy**, then trained for 3000 steps
on the same 20 songs (8 held-out). This is the same interface/loss, only current-policy prefixes and
more training.

| 8-song mean | human | v3 | 300-step embedding | 3000-step iterative |
| --- | ---: | ---: | ---: | ---: |
| notes | 2056 | 2199 | 1743 | **2050** |
| rows/bar | 10.04 | 9.77 | 8.52 | **9.70** |
| cells/row | 1.59 | 1.71 | 1.43 | **1.58** |
| hold | 0.184 | 0.187 | 0.072 | 0.078 |
| density sd | 3.20 | 5.69 | 3.05 | 3.82 |
| one-hand | 2.13 | 7.53 | 2.71 | 1.97 |
| ident_run | 3.38 | 23.0 | 3.88 | 3.00 |
| star signed / abs | - | +0.72 / 0.80 | -0.57 / 0.62 | **+0.08 / 0.53** |
| star slope / corr | - | 1.20 / 0.83 | 0.89 / 0.87 | 0.61 / 0.76 |

Teacher-forced rows mean 1.000; generated notes are 2050 vs 2056 human (ratio 0.997). The collapse
on 2170099 is gone:
1.95 vs target 2.14, 243 notes vs 91 before; teacher-forced E[rows] 229.7 vs 219 gold. 434405 is
3.83 vs 3.37, 1557840 3.87 vs 3.20, 2163301 4.12 vs 3.75, 1386965 4.79 vs 4.37. The remaining
failure is concentrated in 1677199 (4.02 vs 5.62; teacher-forced cell ratio 0.851, generated 2628
notes vs 4180 human) and the low hold rate.

The 20-song training loss reaches 0.0018 by step 3000, so this run is now **data-limited / overfit**
rather than under-trained at 300 steps. The plan head's event channel also drifted over 3000 steps
(13.1% mean; 2170099 events -33%; 1677199 -26%). Next: more training songs and another current-policy
DAgger round, plus event/state calibration; not another interface change.

## Formal full-corpus DAgger, 8000 steps (job `13342212`)

The formal run used the whole non-held-out teacher corpus (**16,290 examples** after 5 skipped
charts) and **1,000 self-prefix charts** generated by the v4a9 policy. Steps 8000, lr 1e-4,
slow lr 1e-5, accumulation 4, 50% self / 50% teacher, match 0.5, plan-head chart-level 1.0.
The job completed normally in 5:42:11. This is the first evaluation on the full 30-song set with a
fully trained model, so it supersedes the 8-song directional numbers as the headline estimate.

| 30-song mean | target | human | v3 | v4a10 formal |
| --- | ---: | ---: | ---: | ---: |
| notes | - | 1729 | 2052 | 1916 |
| rows/bar | - | 9.596 | 9.387 | 9.455 |
| cells/row | - | 1.445 | 1.594 | 1.482 |
| jack | - | 0.023 | 0.111 | 0.046 |
| hold | - | 0.213 | 0.226 | 0.271 |
| density sd | - | 3.271 | 5.205 | 4.565 |
| one-hand | - | 3.266 | 8.248 | 4.350 |
| `ident_run` | - | 2.867 | 22.300 | 6.733 |
| star signed / abs | - | - | +0.74 / 0.95 | **+0.56 / 0.78** |
| star slope / corr | - | - | 1.64 / 0.91 | **1.33 / 0.86** |
| `\|err\|>1 / >2` | - | - | 7 / 4 | **6 / 3** |

The star error and most texture metrics improve over v3 (hold is the exception: 0.271 vs 0.226,
human 0.213), but the acceptance gate is not met: signed
is +0.56 (gate <= +0.3) and slope is 1.33 (gate <= 1.3). The aggregate note count now
**over-generates** (+10.8%; 57,486 vs 51,878). The old “under-generation” reading came from
`count_probe`'s `GEN` line dividing generated notes by `gold_cells`; `gold_cells` also counts hold
tails, so it inflated the denominator by the hold share. The corrected 8-song ratios are in the
earlier sections.

The teacher-forced probe is still locally calibrated: mean row ratio 0.998, cell ratio 0.999. The
plan head is also calibrated overall: rows signed +0.006 / relative 13.8%, cells signed -0.006 /
relative 11.4%, window r 0.884, per-row r 0.710. The residual is therefore not global density
prediction. It is **within-song row/cell realisation**:

- 1347618: plan 14.13 rows/bar, generated **10.89**, cells 2.32 vs human 1.49; star 9.45 vs 5.66.
- 2163301: plan 10.16 rows/bar, generated **16.61** vs human 8.41; star 7.31 vs 3.75.
- 1386965: rows are close (13.46 vs 12.89) but cells 2.19 vs 1.50 and jack 0.344; star 7.45.
- 2019520: cells 1.58 vs 1.36; star 8.68 vs 7.42.
- 1677199: generated notes 3391 vs 4180, cells 1.97 vs 2.38, hold 0.657 vs 0.000; star 4.69.
- 2170099: rows 6.34 vs 9.12, but star 2.16 vs 2.14; the old count collapse is gone (253 vs 278
  notes), while the row path is still low.

The previous 8-song set now shows why the directional result did not generalize. On the same eight
songs, v4a9 is still better (signed/abs +0.08/0.53) than the formal model (+0.81/1.04), because the
formal model over-generates 2163301 (7.31 vs 4.12) and 1386965 (7.45 vs 4.79). The full-corpus
model is the better 30-song estimate, but it does not subsume v4a9 on that subset.

### Oracle and plan-strength check (job `13351589`)

Three worst over-generated songs, using the formal checkpoint. `oracle` supplies the human plan;
`planx4` multiplies the trained `plan_proj` by four (a diagnostic, not a trained model). This
separates “the plan is too weak” from “the decoder cannot follow a plan at all”.

| song | arm | rows/bar | cells/row | hold | jack | stars |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1347618 | human | 14.08 | 1.49 | 0.002 | 0.000 | 5.66 |
| 1347618 | predicted | 10.89 | 2.32 | 0.013 | 0.143 | 9.45 |
| 1347618 | oracle | **14.11** | **2.42** | 0.004 | 0.149 | 9.61 |
| 1347618 | planx4 | 14.60 | 1.96 | 0.049 | 0.159 | 10.20 |
| 2163301 | human | 8.41 | 1.58 | 0.577 | 0.009 | 3.75 |
| 2163301 | predicted | 16.61 | 1.57 | 0.223 | 0.131 | 7.31 |
| 2163301 | oracle | **8.95** | 1.73 | 0.379 | 0.050 | 4.38 |
| 2163301 | planx4 | 9.77 | 1.64 | 0.420 | 0.038 | 5.52 |
| 1386965 | human | 12.89 | 1.50 | 0.297 | 0.008 | 4.37 |
| 1386965 | predicted | 13.46 | 2.19 | 0.020 | 0.344 | 7.45 |
| 1386965 | oracle | 13.67 | 1.83 | 0.094 | 0.152 | 6.64 |
| 1386965 | planx4 | 14.05 | 1.94 | 0.147 | 0.120 | 6.33 |

The row plan is realisable: oracle fixes 1347618 (10.89→14.11) and 2163301 (16.61→8.95), and a
four-times stronger projection also moves 2163301 to 9.77. But fixing rows does **not** fix the
star rating: 1347618's cells rise to 2.42 and star to 9.61 even with the human plan; 1386965's
cells fall to 1.83 but its star is still 6.64. The remaining gap is the cell/state texture
(3-key chords, jacks, holds) and the weak trained plan projection, not a missing row target. A
second DAgger round may help the texture, but it should not be the only next step.

This is a real improvement over v3, not a gate pass. The remaining failures are pattern/texture
realisation (cells/row, jacks, holds), not exposure bias alone: the teacher-forced count is
calibrated, and the model now over-produces notes overall. A second DAgger round from v4a10 is
plausible, but the per-song decomposition says to fix the decoder's within-window row/cell
conditioning first; more global density training will not move 1347618's cells from 2.32 to 1.49.

## Formal loop-aware DAgger (job `13355888`, v4a15)

This is the full-corpus screening run: 16,295 teacher charts, the existing 1,000 v4a9 prefixes
(no prefix regeneration), six random plus loop cuts, contrast 0.2 with 10% loop-prefix
oversampling. It completed in **3:08:00**.

| 30-song mean | human | v3 | v4a10 | v4a15 |
| --- | ---: | ---: | ---: | ---: |
| notes | 1729 | 2052 | 1916 | **1868** |
| rows/bar | 9.596 | 9.387 | 9.455 | 10.008 |
| cells/row | 1.445 | 1.594 | 1.482 | **1.468** |
| jack | 0.023 | 0.111 | 0.046 | 0.074 |
| hold | 0.213 | 0.226 | 0.271 | **0.197** |
| density sd | 3.271 | 5.205 | 4.565 | **4.294** |
| one-hand | 3.266 | 8.248 | 4.350 | **4.194** |
| `ident_run` | 2.867 | 22.300 | 6.733 | **4.900** |
| star signed / abs | - | +0.74 / 0.95 | +0.56 / 0.78 | **+0.53 / 0.69** |
| star slope / corr | - | 1.64 / 0.91 | 1.33 / 0.86 | **1.05 / 0.90** |
| `\|err\|>1 / >2` | - | 7 / 4 | 6 / 3 | **6 / 1** |

Training loss did not converge in a strict sense: the first-100 mean is 0.605, the last-1000 mean
0.537 (sd 0.139), the last-100 mean 0.538, and the final step 0.699. The late slope is about
-0.03 per 1000 steps, so it is a noisy plateau rather than a converged endpoint. The loss mixes
teacher and self-prefix batches and includes the contrast term, so it is not a validation signal.

The absolute star error and slope now pass the no-regression gate; signed +0.53 still misses the
<= +0.3 gate. The repetition gate passes cleanly: **0/30** pattern warnings, and the key loops are gone —
Tenkai/1347618/2019520/1677199 each have top-16 count 1. The distribution of the most frequent
16-row pattern is human median 2/p90 5/max 25, v4a10 median 1/p90 24/max 66, v4a15 median **1**/
p90 **1**/max **1**; the v4a10 warning count is 3/30. Tenkai moves
4.51→4.82, 1347618 9.45→6.09, 2019520 8.68→8.37, 1677199 4.69→4.42, 2170099 2.16→2.72. The
remaining star error is a broad over-rating (2163301 +2.18, 1386965 +1.79, 1072867 +1.28) plus
1677199 under by 1.20; it is no longer the loop failure.

Teacher-forced rows/cells are **0.998/0.994**, the plan head is rows −3.1% / cells −2.7% (window
r 0.882), and generated notes are 1.080× human. The plan path is still weak (predicted/zero plan
tracking 1.055/1.050), so the difficulty gate is not passed even though the star slope is fixed.
This is a **candidate**, not the final generator.

## Plan-authority probe (job `13369507`, v4a16)

`--plan-gain` multiplies the projected plan (`plan_proj(plan)`) without changing any checkpoint
weight. `0` removes the plan from the decoder, `1` is the trained signal, and `>1` tests whether an
accurate plan is simply under-weighted. The probe uses the three worst over-generated songs, seed 0
and temperature 1.0; it is a diagnostic, not a 30-song result.

| song | target | gain 0 | gain 1 | gain 2 | gain 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2163301 | 3.75 | 5.01 | 5.93 | 5.97 | **4.41** |
| 1386965 | 4.37 | **5.53** | 6.16 | 6.23 | 6.02 |
| 1677199 | 5.62 | 5.93 | **5.57** | 5.52 | 5.20 |

Per-window rows against the human plan (the plan head predicts this profile with r 0.882, so the
human plan is a proxy for the conditioning target):

| gain | produced/plan | slope | intercept |
| ---: | ---: | ---: | ---: |
| 0 | 1.177 | 1.309 | −1.54 |
| 1 | 1.169 | 0.662 | 5.92 |
| 2 | **1.006** | **0.845** | **1.88** |
| 4 | 0.916 | 0.849 | 0.78 |

This is the useful result: **the plan is causally active but under-weighted.** Gain 2 removes the
17% row overproduction and roughly halves the intercept, while gain 4 starts under-producing.
The star rating does not follow the row correction: 2163301 only moves 5.93→5.97, 1386965 moves
6.16→6.23, and 1677199 moves 5.57→5.52. Rows are no longer the whole story there; cells and
texture are. Gain 4 is not a solution either, despite a lower mean signed error: it helps 2163301
but leaves 1386965 at 6.02 and makes Shoujo A easier than its target. The v4a15 run already had the
detached output-plan match loss at weight 0.5; these numbers show why an accurate predicted plan
and a match term can coexist with weak decoder authority.

**Next:** train a short decoder-side fine-tune with gain 2 and the expected-count consistency
term, then add run-length texture channels only after the decoder follows the plan. Do not use a
fixed inference gain as the final controller.

## Pattern-level repetition and the Tenkai loop (jobs `13351713`, `13351858`)

The `ident_run`/`rep25` audit missed a larger failure: a repeated **sequence of rows**, not a row
or a column. Here “top-16” means the most frequent window of **length 16 rows**, not a top-16
list of patterns. The row token is `(gap from the previous row, active columns)`, so the pattern is rhythm-aware
rather than columns-only. The 16 is a **context window**, not the loop period: a period-1 or
period-2 loop is detected because its 16-row contexts repeat. For a period-2 loop the top count is
split between the two phases, so count and coverage must be read together. A 16-row cycle repeated
R times gives roughly R matching windows; a 16-row cycle seen only once is not a loop. For loops
longer than 16 rows or loops with variation, use k=32 / longest-repeated-substring as a second
view. The metric is discrete: it is used for evaluation and to select cuts/negatives, never as a
differentiable loss.

| arm | top-16 median | p90 | max | charts with top-16 >= 20 |
| --- | ---: | ---: | ---: | ---: |
| human | 2 | 5 | 25 | 1 / 30 |
| v3 | 1 | 27 | **497** | 4 / 30 |
| v4a10 | 1 | 24 | **66** | 4 / 30 |

A 1,000-chart training sample has median 2, p90 4, p99 17, max 41, and 6/1000 charts at >=20, so
long repeats are rare but not absent. The model's median is fine; its **tail** is the problem.

Tenkai is the clearest case. The repeated 16-row cycle is not a single-note 0-1-2-3 stair (I
misread the condensed string earlier); it is the two-note chord alternation **`[0,1]` ↔ `[2,3]`**,
65 occurrences, bars 42–64, with a union coverage of **158 rows (10.5%)** and a span of 343
rows. Human and generated density in that section are almost identical (14.43 vs 14.96 rows/bar, 1.76 vs 1.89 cells/row), so the loop is not
required by the note count.

Controlled decoding on the same checkpoint and seed:

| variant | notes | stars | top-16 | union rows | what changed |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline | 2366 | 4.51 | 65 | 158 | — |
| seed 1 | 1441 | 4.41 | 39 | 106 | different loop `[0,2]` ↔ `[1,3]` |
| seed 2 | 2601 | 5.12 | 2 | 24 | loop gone |
| temperature 0.8 | 2555 | 5.14 | 394 | 469 | `[0,1]` repeated, much worse |
| temperature 1.2 | 2243 | 4.94 | 1 | 16 | loop gone |
| top-k 50 | 2366 | 4.51 | 65 | 158 | identical notes |
| plan zero | 2534 | 5.03 | 1 | 16 | loop gone |
| plan oracle | 2711 | 5.99 | 2 | 18 | loop gone |
| role-joint | 2756 | 4.85 | 2 | 32 | loop gone |
| no cache | 2366 | 4.51 | 65 | 158 | identical |
| no logit-adjust | 2366 | 4.51 | 65 | 158 | identical |
| struct-bias −0.3 | 2629 | 5.26 | 47 | 150 | still looping |

No-cache, no-logit-adjust and top-k 50 produce identical note sequences, so it is **not a
KV-cache bug, logit-adjustment bug, or top-k artifact**. It is a sharp, seed-dependent mode of
the decoder: the same section can fall into a symmetric hand-alternation
mode, a different one, or no loop. Higher temperature breaks the mode but costs star error; lower
temperature makes it worse.

The plan profile in windows 5–7 (bars 40–63) asks for 15.0–15.8 rows/bar and 1.55–1.65
cells/row; window 8 (bars 64–71) drops to 10.18 rows/bar and 1.37 cells/row. The generated loop
runs bars 42–64 and ends when the plan drops. It produces 14.96 rows/bar and 1.89 cells/row: it
meets the row target with a low-entropy two-chord template. The plan has no texture/diversity channel, and the match loss only constrains counts, so this is a valid count solution.

Why did self-prefix training not remove it? The v4a10 run used `self_pair` cuts at 50% or 75% of
the chart and masked everything before the cut (`keep >= prefix_len - 1`). Tenkai has 134 bars, so
the cuts were at bars 67 or 100; the loop is bars 42–64, entirely inside the masked prefix. DAgger
therefore never got a loss on the loop or on the transition out of it. It trained recovery *after*
the cut, not prevention before it. It also used one generated prefix per song and only two cut
fractions. This is a coverage problem in the DAgger objective, not evidence that DAgger should have
fixed this mode. The current training code now samples random cuts plus cuts derived from detected
loop coverage (`--self-cuts`), so a future run no longer has this blind spot.

The audit now prints `repeat-human`, `repeat-base` and `repeat-ours` rows, with a warning when the
top-k count is at least `--repeat-min-count` and coverage is at least `--repeat-min-coverage`.
For the v4a10 run, the default warning rule (k=16, count>=20, coverage>=5%) flags 1347618, Tenkai
and 1677199; 2019520 remains a moderate case below the coverage threshold.

This also explains why the model can improve v3's worst loops (max 497→66) while still having a
heavier tail than human. The residual is mode collapse plus missing texture control, not a global
increase in repetition.

On the 30-song audit the metric ranks the charts the same way the listening check did. v4a10 flags
1347618 (66/141 rows), Tenkai (65/158), 1677199 (33/108) and 2019520 (24/104); the rest are at 1.
Human 415886 is the only human chart above 20 (25/78), and it is a real repeated trill rather than
a model artifact. The v3 tail is 1347618 (497/902), 2019520 (352/622), 1677199 (63/93) and 2163301
(27/42). A threshold of 30 leaves zero human charts and three model charts; a threshold of 20 is
more of a warning and also flags human 415886. This is a useful tail metric, not a binary
"bad chart" label: 2019520 is within the human range and may be intentional repetition.

The metric is also stable across window lengths for the clear failures: Tenkai has 99/83/65/49/33
top patterns at k=4/8/16/32/64, 1347618 has 140/109/66/25/1, and 1677199 has 73/50/33/22/6. This
is why the audit should report several k values, not only 16.

Coverage is the better **severity** axis than count: it says how much of the chart is inside the
repeated pattern, and it does not split a period-2 loop between phases. It must be gated by count,
though. A single occurrence (`count=1`) can cover 13.4% of a short human chart (587439) and 23.5%
of the short v4a10 587439 output; that is one 16-row block, not a loop. Use repeat coverage with
`count >= 2` (or `>=3`) and report count alongside it. Among gated charts, human coverage p90 is
6.2% and max 6.8%; v4a10 has Tenkai at 10.5%, 1677199 at 6.3%, 1347618 at 5.2%; v3 reaches 26.6%.
So coverage ranks Tenkai as the clear severe case, while count is what flags 1347618/1677199 as
persistent even though their coverage is inside the human range.

## Loop-aware DAgger debug (job `13354856`, directional)

Two 400-step arms on 20 training songs (15 with a detected count>=20 loop), starting from
`v4a10_embed_formal.pt`. Both use 50% self-prefix, six random cuts plus loop cuts. The contrast arm
adds `--repeat-weight 0.2`; the cuts arm has no repetition loss. This is a 20-song fine-tune, not a
formal run, and the training loss is low (0.06 by step 400), so the star shifts are directional.

| song | target | arm | stars | notes | top-16 | coverage |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Tenkai 642016 | 4.24 | v4a10 | 4.51 | 2366 | 65 | 10.5% |
| Tenkai 642016 | 4.24 | cuts only | **4.88** | 2677 | **7** | **1.5%** |
| Tenkai 642016 | 4.24 | cuts + contrast | 5.32 | 2576 | **1** | **0.9%** |
| 1347618 | 5.66 | v4a10 | 9.45 | 6231 | 66 | 5.2% |
| 1347618 | 5.66 | cuts only | 9.75 | 6778 | **9** | **0.7%** |
| 1347618 | 5.66 | cuts + contrast | **5.39** | 5245 | **2** | **0.9%** |

The loop-aware cuts alone remove the metric-level loop on both songs (65→7, 66→9). The contrast
term pushes it lower (1 and 2) and fixes 1347618's star error, but overshoots Tenkai (5.32 vs 4.24).
The next debug should sweep the repeat weight (0.05/0.1) and include an old-cut control; the
current result is evidence for the mechanism, not a final recipe. The clear next decision is a
30-song audit of a longer run with the chosen weight and a cuts-only control.

## Repetition debug: weight sweep and longer training

The first 400-step/20-song debug (`13354856`) showed that loop cuts and contrast both remove the
metric-level Tenkai/1347618 loops, but the star changes were small-sample sensitive. Two follow-ups:

- `13355379`: 20 songs, 400 steps, repeat 0.05/0.10. On Tenkai both give top-16 1/16 and star
  5.43/5.45; on 1347618 1/2 and 7.86/8.05. The star effect is not monotonic in the weight.
- `13355548`: 113 songs, 400 steps, cuts vs contrast 0.2. Tenkai: cuts 5.33/top16 16, contrast
  4.37/top16 7. 1347618: cuts 8.28/top1, contrast 7.43/top60 — the loop moved, not fixed.
- `13355624`: 113 songs, **1000 steps**, contrast 0.2. Tenkai 4.53/top4, 1347618 7.82/top3; loops
  are gone and Tenkai is close to its 4.24 target. But a held-out check (`13355752`) shows star
  drift elsewhere: 2019520 8.68→10.02, 1677199 4.69→5.98, 2170099 2.16→3.06.

The loop fix itself is now reproducible when training is long enough; the star/density drift is a
small-training-set effect or an over-correction and is not a formal result. The next run is the
full-corpus DAgger with loop cuts and contrast 0.2, followed by the 30-song audit. Do not promote
any of the 20/113-song checkpoints.

## How to reproduce

The 30-song set is excluded from training by `--exclude-sets` in `configs/v3.toml`. Generation and
audit commands are in `docs/HPC.md`; the metrics live in `scripts/hpc/audit_compare.py`.


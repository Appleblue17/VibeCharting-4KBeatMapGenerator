# v2 style regression: hand-pair alternation and its density collapse

Playtest of formal5 (v2, 15k steps) reported two style problems that v1 (formal4) did not show:

1. the model leans on the "12 chord - 34 chord - 12 chord ..." figure (consecutive two-note chords
   alternating between the left pair columns {0,1} and the right pair {2,3}) in every song;
2. in steady sections it suddenly thins out into an easier pattern.

Method: scripts/style_probe.py. A "pair chord" is a row whose active columns are exactly {0,1} or
exactly {2,3}; an "alternating run" is a maximal run of consecutive rows that alternate between the
two pairs. The human baseline is every local chart with >=50 rows (205 charts).

## Finding 1 - the pair alternation is used ~2x too much

| | pair-chord share | runs>=8 per chart | longest run |
|---|---|---|---|
| human corpus (205 charts) | mean 0.138, p90 0.218, p99 0.338 | mean 0.68, p90 2.0, p99 7.9 | mean 5.9, p90 10.6, p99 25.8 |
| formal4 v1, T=1.0 | 0.137 | 1.0 | 9.5 |
| **formal5 v2, T=1.0** | **0.270** | **4.5** | **17.5** |
| **formal5 v2, T=0.7** | **0.304** | **5.5** | **25.2** |

formal5's *average* chart sits near the human 99th percentile for long alternating runs. The worst
case is 1412241_2911240 (4.94*): pair share 0.427, 13 runs of length >=8, longest run **43** rows.
v1 sits on the human baseline, so this is a v2 regression, not the corpus.

## Finding 2 - the "density collapse" is that same pattern

1412241_2911240, formal5 T=1.0, per 8-bar block (style_probe --song ... --chart ...):

| bars | 24 | 48 | 64 | **72** | **80** | **88** | **96** | **104** | **112** | 120 | 128 | 136 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rows | 116 | 65 | 121 | **42** | **52** | 84 | 71 | 82 | 67 | 73 | 70 | 61 |
| pair% | .13 | .14 | .04 | **.02** | **.19** | **.67** | **.65** | **.74** | **.90** | .55 | .49 | .79 |
| energy | 104 | 98 | 96 | **101** | **105** | 104 | 109 | 110 | 110 | 108 | 104 | 92 |

The reference chart keeps ~100-130 rows/block across this whole span at pair 0.10-0.44; formal4 keeps
~110-141 rows at pair 0.08-0.27. formal5 drops to 42-84 rows while the energy is flat or rising, and
from bar 88 on it spends 55-90% of its rows on the pair alternation. So the "easier pattern" it
switches into *is* the left/right pair figure, and the density drop is partly a consequence: a pair
chord carries two notes, and committing to the alternation excludes the denser vocabulary.

## What it is not, and what to test

The regresser is v2 as a whole. v2 changed three things at once (banded cross-attention, no per-bar
summary tokens, joint 5^4 state head); v1 formal4 has the human pair share and v2 does not, so the
change is in that set. The cheap way to localise it is to generate the same charts from the 500-step
debug checkpoints that vary one factor and run style_probe on them:

- dbg_v2ctrl    dense cross-attention, no summaries, no align, joint head (isolates the band);
- dbg_attn_nosum  v1 stack, no summaries, align kept, independent head;
- dbg_joint15   summaries + align, joint head.

If dbg_v2ctrl matches formal5, the band is not the cause and the objective (no summaries / joint
head) is. Candidate fixes, in rough order of cost: a sampling-time penalty on repeated pair
alternation; restoring a lightweight global context token; or a training regulariser on the state
head's pair-alternation mode.


## Possible causes (analysis, no ablation run)

The 205-chart human joint-state marginal (POS rows, 209,514) is a heavy-tailed 625-way target: only
361 states ever occur, **5 states cover 50%** of rows, 64 cover 90%; entropy 3.64 nats (max 6.44).
Its pair share is 0.140 and its chord-size mix is single 0.540 / 2-note 0.321 / 3-note 0.115 /
4-note 0.024. formal5 samples 0.449 / 0.327 / 0.040 / 0.002: mass moved off singles and triples onto
2-note chords, and specifically onto the two mirror pairs. Its conditional is biased too: after a
pair chord it plays the opposite pair 0.572 of the time (human 0.255) and a single only 0.206
(human 0.533).

Ranked causes:

1. **The joint state head over-commits to the mirror pair states.** This is the one architectural
   difference we can pin: formal4 uses the independent head, formal5 the joint head. Fitting a
   heavy-tailed 625-way categorical from a shared trunk concentrates mass on the few dominant
   states; the pair states are the attractor among the multi-note states, and the tail (35 triples,
   4 quads) is starved. This matches the whole vocabulary shift, not just the pair share.
2. **Loss of global context.** v2 carries no per-bar summary; cross-attention is banded to +/-32
   audio tokens (~5 beats) and self-attention to 16 rows. Nothing tells the decoder it has alternated
   for 20 rows, so a per-step alternation bias becomes an unbounded loop. v1's summaries + dense
   cross-attention could see the phrase; formal4 shows only a mild bias (pair->opposite 0.383).
3. **Exposure bias / error accumulation.** Teacher-forced CE never shows the model its own long pair
   runs, so it is never taught to escape them; each opposite-pair output raises the probability of
   the next. The measured bias is per-step 0.57 vs 0.255 but compounds because the model conditions
   on its own output and (2) removes any counter-weight. This is the most likely amplifier.
4. **The supervised alignment loss was dropped.** It tied each row's cross-attention to its true
   audio token and so kept the decoder policy tied to the audio. In v2 it is off (the band replaced
   it). Consistent with the worst song: formal5's pair share is ~flat across audio novelty
   (low-flux 0.42, high-flux 0.43), i.e. decoupled from the music, where the reference uses pairs
   selectively (low-flux 0.30, high-flux 0.13).
5. **The shipped checkpoint is overfit** (val min at 10k, final 15k is +0.03 past it). Overfitting
   sharpens modes and would amplify an existing attractor; it is not the root cause.

Ruled out: the data (human pair share 0.140, and v1 on the same recipe matches it), temperature alone
(the pattern strengthens as T falls, 0.270 at 1.0 to 0.304 at 0.7, so it is the model's mode, not a
sampling tail), and corpus selection (same top-10000 recipe as formal4).

The one measurement that separates cause 1 from cause 3 is a teacher-forced probe on formal5: if
P(pair -> opposite pair) is already ~0.57 with true prefixes it is a model-distribution bias; if it
is near 0.25 it is exposure bias. That needs only the checkpoint, not training.


## Probe result (job 13129798): no per-step bias; the loop is free-running

Teacher-forced state distribution on 8 held-out charts with true prefixes (data pair share 0.139,
data P(opposite | previous pair) 0.134):

| model | exp pair% T=1.0 | argmax pair% | pair->opp T=1.0 | singles share |
|---|---|---|---|---|
| formal4 (independent) | 0.125 | 0.098 | 0.155 | 0.338 |
| **formal5 (joint)** | **0.132** | **0.132** | **0.109** | **0.515** |
| data | 0.139 | - | 0.134 | 0.540 |

The joint head's per-step distribution is **not** biased toward pairs: its expected and modal pair
shares match the data, its pair->opp is *below* the data, and its chord-size mix (51.5% singles) is
closer to the data than the independent head's (33.8%). Yet the free-running pair share is 0.327,
about 2.5x the teacher-forced 0.132, and free-running pair->opp is 0.572 against a teacher-forced
0.109. The over-production is a **self-conditioning / free-running effect**, not a per-step bias.

Temperature: the teacher-forced expected pair share is nearly flat, 0.131 at T=0.5 to 0.139 at
T=2.0, while pair->opp falls 0.125 -> 0.071 (same direction as v1). So temperature does not remove
a bias -- there is none in the conditional -- it only trades entropy. Free-running, lower T makes
the loop worse (0.270 at T=1.0 vs 0.304 at T=0.7), consistent with a sharper trajectory locking
harder. The joint head draws one 625-way state per row rather than four independent per-column
draws, so its trajectory is more deterministic and nothing in v2 (no summaries, no alignment loss,
banded attention) breaks a pair-heavy context once it arises.

Correction to the section above: the "joint head true bias" hypothesis is not supported by this
probe. The head is calibrated; what differs is the free-running trajectory.


## Temperature sweep and own-prefix probe (job 13130623)

Free-running formal5, four songs, mean over songs:

| T | 0.7 | 1.0 | 1.3 | 1.6 | 2.0 | human |
|---|---|---|---|---|---|---|
| pair-chord share | 0.304 | 0.270 | 0.255 | 0.217 | 0.190 | 0.138 |
| runs >= 8 per chart | 5.5 | 4.5 | 1.75 | 0.25 | 0.0 | 0.68 |
| longest run | 25.2 | 17.5 | 8.0 | 5.5 | 5.0 | 5.9 |

Raising temperature does break the runaway loop: at T=1.6 the long alternations are gone
(0.25 runs>=8 per chart, longest run 5.5, both at the human level) and the pair share falls to
0.217 from 0.270. T=2.0 goes further but starts thinning the charts. So temperature is a usable
mitigation, not a fix: the teacher-forced expected pair share is flat in T (0.131 at 0.5 to 0.139
at 2.0), so this is entropy breaking a feedback loop, and it pays in note-selection noise.

The own-prefix probe confirms the feedback is context-driven. Teacher-forced on the model's OWN
generated chart, the alternation rate is far above the true-prefix value:

| model | prefix | exp pair% | pair->opp |
|---|---|---|---|
| formal4 | true | 0.125 | 0.155 |
| formal4 | own chart (pair 0.176) | 0.208 | 0.611 |
| formal5 | true | 0.132 | 0.109 |
| formal5 | own chart T=1.6 (pair 0.178) | 0.192 | 0.302 |

Both families amplify on their own context; that is the positive feedback that free-running can
run away on. (The formal5 T=1.0 own-prefix run pointed at the wrong directory and produced no
numbers; the T=1.6 run above is the valid one.)


## Correction: human charts DO use long alternations, in build-ups

The earlier claim that human charts never contain long alternations was wrong. In the 205-chart
local corpus (3,814 runs, 199,070 rows):

| run length | >=4 | >=6 | >=8 | >=12 | >=16 | >=24 | >=32 |
|---|---|---|---|---|---|---|---|
| runs | 646 | 249 | 139 | 60 | 43 | 4 | 3 |
| share of runs | 16.9% | 6.5% | 3.6% | 1.6% | 1.1% | 0.10% | 0.08% |

The figure is real (longest run 48) and it is a **build-up device**: for runs of length >=8 the note
density rises across the run in 81% of cases. It is just rare -- only 0.86% of human rows sit inside
a run >=8, and 50 of 205 charts contain one.

The model over-applies the figure but keeps the build-up association:

| group | % rows in runs>=8 | runs>=8 / chart | density rising across the run |
|---|---|---|---|
| human | 0.86% | 0.68 | 81% |
| formal4 T=1.0 | 1.07% | 1.00 | 75% |
| formal5 T=1.0 | **9.58%** | 4.50 | 78% |
| formal5 T=1.6 | 0.27% | 0.25 | **0%** |

So formal5 uses the build-up figure about 11x too often, but still preferentially where density is
rising (78% vs the human 81%) -- it is not random. Raising temperature removes the over-use, but at
T=1.6 the few surviving long runs are no longer build-up-associated (0% rising): it destroys the
intentional figure together with the runaway loop. **A blanket repetition penalty would do the
same**, so the fix must preserve the build-up use rather than suppress the pattern outright. A
length-gated penalty (continuation gets more expensive the longer the run) or a fine-tune on
over-long runs only is the shape to aim for.


## Band-width probe (job 13131751): the window is not the cause

Three paired 500-step checkpoints from the same dbg_attn_nosum init, differing only in the
cross-attention window: timing_v2_16 (banded +/-16), timing_v2_32 (+/-32), timing_v2ctrl (dense,
full memory). Same four songs, T=1.0 and T=0.7; pooled run metrics.

| group | pair% | runs>=8/ch | %rows>=8 | max run | build-up% |
|---|---|---|---|---|---|
| human (16,395 charts) | 0.145 | 0.42 | 0.53% | 128 | 87% |
| v2 band 16, T=1.0 | 0.117 | 0.25 | 0.29% | 11 | - |
| v2 band 32, T=1.0 | 0.115 | 0.00 | 0.00% | 7 | - |
| **v2 dense, T=1.0** | **0.123** | **0.00** | **0.00%** | **7** | - |
| v2 band 16, T=0.7 | 0.099 | 0.50 | 0.68% | 12 | 100% |
| v2 band 32, T=0.7 | 0.103 | 0.25 | 0.23% | 9 | - |
| v2 dense, T=0.7 | 0.105 | 1.25 | 1.91% | 21 | 80% |
| **formal5 T=1.0** | **0.327** | **4.50** | **9.58%** | **43** | 78% |
| formal4 T=1.0 | 0.154 | 1.00 | 1.07% | 18 | 75% |

Two conclusions:

1. **Window width has no effect.** Banded 16, banded 32 and dense cross-attention are
   indistinguishable (pair 0.117 / 0.115 / 0.123; long runs 0.25 / 0 / 0 per chart). The
   "audio window too small" hypothesis is falsified in this comparison.
2. **None of the 500-step debug checkpoints over-use the figure at all** -- all sit at or below the
   human 0.53% rows-in-long-runs, while formal5 is at 9.58% (18x human) and formal4 at 1.07% (2x).
   The over-use is therefore not produced by the joint head, the missing summaries or the band as
   such; it comes with the long fresh formal5 training run.

Caveat: all three probe checkpoints are warm-started (500-step) from a converged v1 model, so they
largely retain the v1 decoder policy. This rules out "a banded window by itself creates the loop",
but not "fresh long training with a banded window creates it" -- that needs a dense run at the same
scale, or a dense/wider fine-tune of formal5 itself.

Also note the full-corpus human numbers: runs>=8 are 0.42 per chart, 0.53% of rows, build-up
association 87%, and the longest human run is 128. The figure is unambiguously human; the model's
problem is frequency and context, not the pattern existing at all.

## Predictive-sharpness / calibration probe (job 13132574): not over-confidence

If the over-use were "the model became too confident" (sharpening == over-fitting), formal5's state
head should be the *most* over-confident model and the clean checkpoints the least. The held-out data
say the opposite.

Full 5^4 joint read out on 8 held-out charts (5490 POS rows), so the independent (formal4) and joint
(formal5, v2) heads are directly comparable. T* is the temperature that minimises teacher-forced CE
on those rows; T* > 1 means the raw softmax is too peaked (over-confident). CE is in nats.

| model | head | init / steps | T* | CE(T=1) | CE gain | Hjoint | maxp | exp pair |
|---|---|---|---|---|---|---|---|---|
| formal5 | joint | fresh 15k | 1.35 | 2.598 | 0.078 | 2.038 | 0.381 | 0.144 |
| formal4 | independent | fresh 21k | 1.50 | 3.503 | 0.144 | 2.722 | 0.240 | 0.130 |
| formal4_15000 | independent | fresh 15k | 1.35 | 3.415 | 0.087 | 2.808 | 0.234 | 0.125 |
| dbg_joint15 | joint | warm 500 | 1.60 | 3.343 | 0.228 | 2.281 | 0.337 | 0.122 |
| timing_v2ctrl | joint | warm 500 | 1.55 | 3.260 | 0.196 | 2.294 | 0.330 | 0.119 |
| timing_v2_32 | joint | warm 500 | 1.40 | 2.961 | 0.104 | 2.291 | 0.337 | 0.123 |
| dbg_v2 | joint | warm 500 | 1.35 | 2.876 | 0.094 | 2.243 | 0.346 | 0.125 |
| data (target) | - | - | - | - | - | 4.144 | - | 0.139 |

1. **Every model is over-confident (T* > 1), and formal5 is the least so** (T* 1.35, smallest CE
   gain). Its absolute entropy is the lowest (2.04 vs 2.24-2.29 for the joint debug models) but that
   sharpness is earned: it is by far the most accurate (CE 2.60 vs 2.88-3.50), hence the
   best-calibrated model, not the worst.
2. **The clean warm 500-step checkpoints are the most over-confident** (T* 1.55-1.60, CE gains
   0.20-0.23): they are too peaked for their accuracy. If over-confidence produced the alternation
   loop these are the models that should loop, and they do not.
3. So the loop does **not** track predictive sharpness or over-confidence. The "sharpening = the model
   over-fitted into a pair attractor" story is not supported by the per-step distribution.

What does separate the families is the conditional on the model's **own** generated context
(teacher-forced over the chart it produced; song 1412241_2911240; true-prefix row for reference):

| model | prefix | chart pair share | exp pair(T=1) | pair->opp(T=1) | Hjoint | maxp |
|---|---|---|---|---|---|---|
| formal5 | true | 0.139 | 0.144 | 0.109 | 2.038 | 0.381 |
| formal5 | own T0.7 | 0.314 | 0.255 | 0.595 | 1.310 | 0.569 |
| formal5 | own T1.0 | 0.412 | 0.357 | 0.567 | 1.479 | 0.508 |
| formal4 | true | 0.139 | 0.130 | 0.155 | 2.722 | 0.240 |
| formal4 | own T0.7 | 0.136 | 0.174 | 0.612 | 1.775 | 0.429 |
| formal4 | own T1.0 | 0.176 | 0.208 | 0.611 | 1.778 | 0.433 |
| timing_v2ctrl | true | 0.139 | 0.119 | 0.065 | 2.294 | 0.330 |
| timing_v2ctrl | own T0.7 | 0.124 | 0.130 | 0.194 | 1.468 | 0.455 |
| timing_v2ctrl | own T1.0 | 0.146 | 0.123 | 0.097 | 1.907 | 0.378 |

The fresh long-trained models (formal4, formal5) roughly **quadruple to quintuple** their
pair->opposite on their own context (0.11-0.16 -> 0.57-0.61); the warm 500-step model keeps it near
the data rate (0.065 -> 0.10-0.19) and its expected pair share does not move at all (0.12 ->
0.12-0.13). formal4 already has the self-reinforcement (0.61) but rarely triggers it, because its own
context only reaches a 0.14-0.18 pair share, so its free-running output stays mild. The pair ->
opposite circuit is built by long fresh training, not by the state head being globally too peaked.

Caveat: the clean checkpoints are 500-step warm fine-tunes while the over-using models are 15k/21k
fresh runs, so "fresh init" and "long training" are still confounded. This establishes that the cause
is a training-dynamics effect and not calibration / over-confidence, but not yet which of the two.

Next test that separates them: continue a clean warm checkpoint (timing_v2ctrl or timing_v2_32) for a
few thousand steps and re-run the own-prefix probe. If the pair->opposite amplification appears, the
effect is training length and a warm start does not protect; if it stays near the data rate, fresh
init is the cause.

## Fine-tune of formal5 (job 13133154): the basin is escapable, but 3k steps only partly

`ft_f5` = formal5 weights, fresh optimizer, step 0, 3000 steps at lr 1e-4, same architecture
(cross_band 32) and data. Step-numbered checkpoints every 500 (`--snapshot-every`) make the
trajectory visible; the in-place `--out` had destroyed formal5's 10k weights.

Validation loss: 0.9578 (start) -> 0.9529 (500) -> 0.9482 (1000) -> **0.9468 (1500)** -> 0.9640
(2000) -> 0.9885 (2500) -> 0.9831 (3000). The fine-tune first recovers part of formal5's
over-fitting gap, then over-fits again; the val minimum is 1500, not 3000.

Pooled style on the same four songs, T=1.0 (human for reference):

| group | pair% | runs>=8/ch | %rows>=8 | max run | build-up% |
|---|---|---|---|---|---|
| human | 0.145 | 0.42 | 0.53% | 128 | 87% |
| formal5 | 0.327 | 4.50 | 9.58% | 43 | 78% |
| formal4 | 0.154 | 1.00 | 1.07% | 18 | 75% |
| ft 500 | 0.219 | 2.75 | 4.49% | 30 | 82% |
| ft 1000 | 0.205 | 2.50 | 4.76% | 20 | 90% |
| **ft 1500** | 0.189 | 1.25 | **2.03%** | 17 | 100% |
| ft 2000 | 0.220 | 2.00 | 2.69% | 18 | 88% |
| ft 2500 | 0.199 | 1.75 | 3.31% | 23 | 86% |
| ft 3000 | 0.175 | 1.50 | 2.94% | 34 | 83% |
| ft 3000, T=0.7 | 0.156 | 2.75 | 5.44% | 32 | 91% |

1. **The fine-tune does escape most of the loop.** Pair share 0.327 -> 0.175, runs>=8/ch 4.50 ->
   1.50, %rows>=8 9.58% -> 2.94% (3x lower); build-up association is preserved (83% vs 78%, and
   human-level 100% at 1500). The loop is a basin a fresh-optimizer fine-tune can leave, not a fixed
   point.
2. **But it is not resolved.** The final still sits at 5.5x the human long-run rate (2.94% vs 0.53%)
   and above formal4 (1.07%); at T=0.7 it is 5.44%. The residual is a few long runs (max 34), not
   pairs everywhere -- pair share is near human (0.175 vs 0.145).
3. **The trajectory is noisy and over-fits again after 1500.** Val loss bottoms at 1500 (0.9468) and
   rises to 0.9831 by 3000; per-song note counts swing across snapshots (one song: 2210 -> 4003 ->
   2899 at 1500/2000/3000). Fine-tuning to the val minimum (early stop ~1500) is the better recipe
   than a fixed 3000 steps.
4. **The self-reinforcement itself weakened.** Own-prefix pair->opposite on the model's own chart fell
   from 0.555-0.596 (formal5) to 0.409-0.555 at step 500 and 0.326-0.375 at step 3000 (true prefix
   ~0.11). So this is not just extra entropy: the context -> opposite-pair circuit is smaller.

Conclusion: the "unlucky basin" framing is roughly right -- a fine-tune can move the model -- but one
3000-step same-objective fine-tune only halves the defect. The practical shape is a short warm-start
fine-tune that early-stops at its val minimum, possibly iterated (fine-tune -> check -> fine-tune),
and/or a small length-gated penalty for the residual long runs.

## 8-song held-out evaluation of ft1500 (job 13141391): at human at T=1.3

Same 8 held-out songs for the model and for their human reference charts (human8), so the style
comparison is apples to apples (the earlier 4-song table compared the model to the whole-corpus human
mean, which overstates the baseline for these easier songs):

| group | pair% | runs>=8/ch | %rows>=8 | max run | build-up% |
|---|---|---|---|---|---|
| human, same 8 songs | 0.172 | 0.12 | 0.22% | 11 | 100% |
| ft1500, T=1.0 | 0.120 | 0.00 | 0.00% | 5 | - |
| ft1500, T=1.3 | 0.168 | 0.12 | 0.29% | 15 | 100% |

At T=1.3 the fine-tuned model matches the human alternation statistics on the same songs almost
exactly (pair 0.168 vs 0.172, 0.12 vs 0.12 long runs per chart, 0.29% vs 0.22% rows, build-up 100%);
at T=1.0 it is slightly conservative. So the earlier 4-song residual (2.03% rows) was concentrated in
the one dense 4.94* song, not the typical case. **The loop is resolved on the held-out set.**

Accuracy and audio alignment on the same 8 charts (formal5 row from the earlier compare45 run):

| model | event micro-F1 T=0 | T=1.0 | onset F1 T=1.0 | energy corr | onset ratio | swap corr |
|---|---|---|---|---|---|---|
| formal5 | 0.241 | 0.221 | 0.793 | 0.58 | 0.646 | 0.00 |
| ft1500 | 0.229 | 0.195 | 0.789 | 0.54 | 0.646 | -0.03 |
| ft3000 | 0.236 | 0.193 | 0.817 | 0.54 | 0.638 | +0.01 |

The fine-tune costs ~0.02-0.03 event F1 and ~0.04 energy corr, keeps onset F1 and the audio
alignment, and fixes the style. ft3000 over-generates at T=1.0 (1659 events/chart vs the 1332
reference), confirming 1500 is the better stopping point. T=1.3 is the operating point that matches
the human alternation rate; T=1.0 is a slightly conservative alternative.

# Style audit — why the output is messy, jack-y and plain

Answers the three complaints from the v2 playtest ("messy placement", "sudden quick jacks",
"boring rhythm") with measurements on the same 30 held-out charts used by
[COMPARISON.md](COMPARISON.md), the 5 difficulty-matched playtest charts, and the human corpus.
Analysis code: `scripts/style_report.py` (rhythm/pattern/jack) and the extended
`scripts/probe_attention.py` + `probe_context.py` (attention/context).

## 0. Summary

| complaint | measured | verdict |
|---|---|---|
| ignores context, places notes "randomly" | chord-shape entropy **0.97** vs human **0.81**; cross-attention entropy 0.23; decoder reads **0.0** of the per-bar summaries | **real**, two independent causes |
| sudden quick jacks | jack fraction **0.20** vs human **0.03** (unmatched); **0.02 vs 0.015** after difficulty matching | mostly a **difficulty-control** artefact, small residual |
| boring 8th "metronome" | at matched difficulty 16th-note share **0.09 vs 0.15**, 8th-aligned row gaps **0.81 vs 0.58**, notes/row **1.78 vs 1.42** | **real** in the difficulty-corrected regime |

Mapperatorinator tracks the human reference on every one of these numbers (chord entropy 0.82,
jacks 0.04, 16ths 0.17, notes/row 1.44), so the gaps are objective design choices, not an
unavoidable property of the task.

## 1. The decoder never reads the encoder's global context

`probe_attention.py` teacher-forces one whole song and measures the decoder's cross-attention.
`formal4` 21k (already in the run log) and `dbg_ctrl` (the recommended checkpoint) agree:

| checkpoint | norm. entropy (1=uniform) | mass within ±1 audio token | corr(attended, true) | **summary mass** |
|---|---|---|---|---|
| `formal4` 21k, teacher | 0.238 | 0.62 | +1.00 | — |
| `dbg_ctrl`, teacher | 0.234 | 0.64 | +1.00 | **0.000** |

The supervision did exactly what ISS-27 asked — but over-shot. Attention is a ~7-token spike
centred on the row's own grid slot, and the 150 per-bar summary tokens (the only whole-song /
whole-bar channel in the encoder memory) receive **exactly zero** mass in every layer, for both
BAR and POS rows.

`probe_context.py` makes it causal. Teacher-forced top-1 agreement and KL of the joint head
when the summary rows of the memory are replaced:

| ablation | top-1 agree | mean KL |
|---|---|---|
| control (identity) | 1.000 | 0.000000 |
| summaries = cross-bar mean | **1.000** | **0.000000** |
| summaries = zero | 0.956 | 0.051 |

Replacing every bar summary with their average changes *nothing* the head predicts: the per-bar
content is never used. (Zeroing perturbs the encoder's audio representations slightly, which is the
0.96/0.05 row.)

**Why.** `attention_alignment_loss` (train.py) computes cross-entropy of the attention
distributions *sliced to the audio tokens*, `q = attn[:, :audio_len]`, against a Gaussian
target normalised over the audio. It is deliberately not renormalised, so the minimum is q = target
on the audio and **zero on the summaries** ("with no mass on the summaries so they stop absorbing
attention", ISS-27). The target is also the row's own `(bar, pos)` — a coordinate the
decoder already has through `dec_inbar_pos` — so the loss rewards "look where you already
are", not "find the onset". Combined with the decoder's own banded self-attention (16 rows, well
under one bar), the model is a purely local audio reader.

## 2. Random chord shapes: per-column sampling of a joint problem

`style_report.py` measures the entropy of the row's 4-key activity mask (15 shapes).
30 held-out charts:

| | notes/row | jack≤¼beat | mask entropy | 8th-aligned gaps |
|---|---|---|---|---|
| human reference | 1.44 | 0.032 | 0.811 | 0.51 |
| **ours** (`dbg_ctrl`) | **2.04** | **0.201** | **0.975** | 0.32 |
| ours (`formal4_15000`) | 1.84 | 0.139 | 0.963 | 0.38 |
| Mapperatorinator | 1.44 | 0.036 | 0.816 | 0.50 |

The model does not just over-produce chords; it chooses *which* chords almost uniformly at random.
The mechanism is temperature-dependent, which pins it on the state head (`dbg_ctrl`, one song):

| temperature | notes/row | jack | mask entropy | bar-repeat (lag 1) |
|---|---|---|---|---|
| 0 (greedy) | 1.96 | 0.001 | **0.752** | **0.38** |
| 0.5 | 1.94 | 0.012 | 0.966 | 0.03 |
| 1.0 | 2.00 | 0.192 | **0.991** | 0.00 |

Greedy keeps a small, highly repeated shape vocabulary — *more* structured than the human
reference. Sampling destroys it. The state head is four **independent** 5-way softmaxes
(`state_out`), so sampling draws the four columns from the product of their marginals, not
from the joint, and as the per-column marginals flatten with temperature the product tends to the
uniform distribution over all 15 chord shapes. The training CE is per-cell and cannot see the
joint, so nothing penalises this. This is the same effect the development log noted for density
("sampling the four column states independently over-produces chords … sampling the joint pattern
should be better", `DEVELOPMENT-LOG.md` §"Greedy decoding collapses…"); the shape entropy
shows it is a structure problem, not just a count problem, and it is why the `chord_count_loss`
(expectation matching) was inert.

## 3. Jacks are mostly the difficulty conditioning

Human jack fraction rises steeply with difficulty (local corpus sample, `--corpus`):
0.000 below 2★, 0.000 [2,3), 0.025 [3,4), 0.029 [4,5), 0.076 [5,8). The model learned and
amplified that slope. `dbg_ctrl`, one song, T=1.0, difficulty swept:

| target difficulty | 1.0 | 3.0 | 5.0 | 7.0 |
|---|---|---|---|---|
| jack fraction | 0.007 | 0.061 | **0.281** | 0.235 |
| 16th share | 0.11 | 0.22 | 0.36 | 0.33 |

The 30-chart gap (0.20 vs 0.03) largely collapses once the achieved star rating is matched
(playtest: **0.020 vs 0.015**), which is what the difficulty-reweighted sampling and the
target-search in the v2 bundle already bought. The residual is the independent-column effect above
(temporal same-column draws are not coupled either).

## 4. The "plain 8th" rhythm

On the 5 difficulty-matched playtest charts:

| | notes/row | 16th share | 8th-aligned gaps | pos entropy |
|---|---|---|---|---|
| human | 1.42 | 0.15 | 0.58 | 0.287 |
| **ours (matched)** | **1.78** | **0.09** | **0.81** | 0.237 |
| Mapperatorinator | 1.44 | 0.15 | 0.60 | 0.277 |

When the difficulty overshoot is removed, the model has too few 16th rows and compensates by
stacking more simultaneous notes — exactly the perceived "plain 8th jack style". Two structural
reasons:

- **The encoder is 8× coarser than the output grid** (ISS-26 Gap 1). At `conv_stride=8` the
  audio is 6 tokens/beat; a 16th note is 1.5 tokens. The align loss target
  (`pos // conv_stride`) maps a 16th (12 slots) and a 24th (8 slots) to the *same* token, so
  the one audio-alignment signal the model gets cannot distinguish them.
- **No useful output-side onset reward.** `onset_prior_loss` was tried (job 12990739, 3000 steps
  from `formal3`) and **rejected**: the position CE is already a one-hot target at the true row, so a
  generic flux prior over the same variable can only pull the distribution toward the flux and away
  from the label, and human rows are in fact ~random in that flux (`onset_pct` 0.49–0.52). The run
  agreed (val 1.13–1.15 vs formal3's 1.032; acceptance corr +0.31 vs +0.55 reference). The objective
  still admits the audio-independent difficulty-conditioned marginal (ISS-25), but the prior is not
  the fix; the joint state head (workstream A) is, by freeing the row budget.

## 5. Decisions and plan

The agreed work and acceptance criteria are in [PLAN-STYLE-FIXES.md](PLAN-STYLE-FIXES.md). As of the 2026-10-15 review:

1. **Joint state head + joint sampling — accepted, start here.** Predict the 4-key state jointly (a 15-way chord mask
   followed by the per-column states, or a 625-way joint state) instead of four independent
   softmaxes; sample from the joint. This directly targets shape entropy, chord count and jacks,
   and it is the cheapest change with the largest expected effect. Gate it on `style_report.py`
   (mask entropy, notes/row, jack) *and* listening, not on the corr proxy.
2. **Output-side onset prior and stem-stride reduction — both rejected.** The onset prior is a
   redundant, anti-correlated version of the position CE (see §4) and was already measured
   (12990739); the stride stays 8 because the stem's 0.69-beat receptive field aliases fine detail
   into the tokens (ARCHITECTURE.md §5) and the stride-3/6 experiments did not generalise. A probe
   (plan C2) decides whether a parallel fine branch is needed; a split-temperature decode (C3) is
   the cheap rhythm knob.
3. **Neutralise the attention loss — accepted.** Either widen σ (1.5 → 6–10 tokens) and fold the summaries
   into the target (renormalise over the full memory), or replace it with the output onset term and
   decay it after warm-up. The current loss buys alignment at the cost of the entire global-context
   channel and is circular for the position decision.
4. **Widen the decoder self-attention** (band 16 rows, under a bar) or give BAR tokens a real
   running-summary role, so within-chart pattern context is available at all.

## Caveats

- The 30-chart set is the same used in COMPARISON.md; both systems trained on
  `project-riz/osu-beatmaps`, so this measures style, not held-out generalisation.
- The human difficulty bins are the local 205-chart cache, not the full 16,400.
- `ours_match.osu` and the temperature/target sweeps are single songs / single seeds.
- The corr proxy used to date does **not** see any of these style metrics; selection should add
  `style_report.py` and listening.

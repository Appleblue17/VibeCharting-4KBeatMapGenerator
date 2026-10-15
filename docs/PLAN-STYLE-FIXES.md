# Plan — style fixes (branch `style-fixes`)

Implements the ranked proposals in [STYLE-AUDIT.md](STYLE-AUDIT.md) §5 against the real defects the
listener named. **No model code is changed until each workstream's design is reviewed**; this
document is the plan and the acceptance contract.

## Decisions from the 2026-10-15 review

| item | decision |
|---|---|
| joint state head | **yes — start here**, expected biggest gap |
| reduce stem stride 8 → 4 | **no.** Overhead is high and the conv may already carry the fine detail; gate on a probe instead |
| attention loss | **yes.** Reduce its strength and/or add a summary-attention guidance; survey in [ATTENTION-SURVEY.md](ATTENTION-SURVEY.md) |

## Two questions answered

### Are the conv weights shared across positions?

**Shared.** `ConvBlock.conv` is an `nn.Conv1d`: one kernel applied at every time step, so all
tokens use the same weights (translation-equivariant). `GroupNorm(1, C)` normalises over channels
and the whole sequence per sample — also not position-specific. The only position-specific parts of
the audio path are (a) the strided geometry, i.e. token `t` always pools input frames around
`stride * t`, so the sampling phase is fixed, and (b) `enc_pos`, an absolute embedding added
*after* the stem. So: shared weights, fixed phase, no position-specific convolutions.

### Can the conv already represent 16th/24th detail (so the stride need not shrink)?

The stem (`strides 1,2,2,2`, kernel 5) has receptive field
`1 + Σ (k-1)·Π_{j<i} s_j = 1 + 4 + 4 + 8 + 16 = 33` mel frames = **0.69 beat**, versus an output
stride of 8 frames. Adjacent tokens' receptive fields overlap by 25 frames, so the stem is
**oversampled ~4× relative to the token rate** and a sub-token onset sits inside several tokens'
windows. The stride therefore does not by itself discard 16th/24th information — it *aliases* the
fractional offset into the token features, which the conv can in principle encode. This matches the
existing stride-3/stride-6 experiments, which did not generalise (`configs/formal4.toml`).

The likely real bottlenecks are (i) `alignment_index` quantising the target with
`pos // conv_stride`, so a 16th (slot 12) and a 24th (slot 8) map to the **same** audio token,
and (ii) no output-side onset term at all. Both are cheap and are planned below; the stride stays 8
unless the probe in C2 shows the encoder genuinely cannot separate 16th from 24th.

## Workstream A — joint state head (start here) — **DONE, accepted** (see [WS-A-JOINT-STATE.md](WS-A-JOINT-STATE.md))

Paired debug ablation (jobs 13092816/13092817): the joint head cuts generated `mask_ent` 0.946→0.736 and jacks 0.151→0.036 at T=1.0 and 0.835→0.638 / 0.093→0.000 at T=0.5, with notes/row 1.71→1.23, while the teacher-forced per-column marginals are unchanged — the win is the joint sampling. It over-corrects at T=0.5, so the operating point needs a short tune.

**Problem.** `state_out` is four independent 5-way softmaxes. Sampling draws each column from
its own marginal, i.e. from the **product** of marginals, not from the joint; at temperature the
product flattens toward the uniform distribution over the 15 chord shapes (STYLE-AUDIT §2). Per-cell
CE cannot see the joint, which is why `chord_count_loss` was inert.

**Options.**

- **A1 — two-stage: 16-way chord mask, then per-column state conditioned on the mask.** Coarse and
  data-efficient; needs a consistent hold-transition mask.
- **A2 — one 5⁴ = 625-way joint state softmax.** Exact joint, drop-in head
  (`Linear(d_model, 625)`), sampling is exact. Recommended first try; the legal joint set given the
  open holds is a precomputed boolean mask over the 625 states.
- **A3 — autoregressive over columns** (predict col0, then col1 | col0, …). Same joint, more code.

**Also add `jack_weight`** (already implemented): the joint head fixes *within-row* shape
entropy and chord count, but jacks are a *temporal across-row* correlation, so a complementary term
is still needed.

**Changes.** `state_out`/`_pick_states`/`_generate_*` + `train.batch_loss`; keep
checkpoint compatibility by inferring `state_head` from the weight shape (as `head_mode` and
`time_embed` already are).

**Acceptance (30 paired charts + 5 playtest, T=1.0).** `mask_ent` ≤ 0.87 (human 0.81) and
`notes/row` ≤ 1.6 (human 1.44); `jack` ≤ 0.06 at matched difficulty; bar-repeat > 0.10 at
T=1.0 (recovering the greedy structure under sampling, STYLE-AUDIT §2); val loss within +2% of the
control; corr(rows/bar, energy) not worse by >0.02 absolute; and a blind listen that the randomness
is gone.

**Staged for the debug queue (2026-10-15).** `configs/dbg_joint15.toml` (A2) and
`configs/dbg_jointctrl.toml` (unchanged head) are identical except `state_head`; both warm-start
from `formal4_15000`, train 500 steps at limit 4000 / accum 4 / lr 2e-4, then generate 3 songs at
T=1.0/0.5 and run `style_report.py` + `probe_state_calibration.py`. The joint head is initialised
as the **product of the checkpoint's per-column marginals** (`init_joint_head_from_independent`), so
both arms start at the same row distribution, and the joint CE is divided by `COLUMNS` so the state
term has the same scale as the independent head's per-cell CE (locked by
`test_joint_state_ce_equals_the_independent_ce_at_the_product_init`). Jobs 13092816 (ctrl) /
13092817 (joint).

## Workstream B — neutralise the attention loss (second)

**Problem.** The CE is over the audio-only slice, so its minimum is zero mass on the summaries
(measured 0.000), and its target is the row's own `(bar,pos)`, a coordinate the decoder already
has. See [ATTENTION-SURVEY.md](ATTENTION-SURVEY.md): no surveyed method combines full weight, a
spike, a self-position target and a restricted key set.

**WS-A does not resolve this (measured).** The joint-state-head ablation leaves cross-attention
unchanged (summary_mass 0.002 in both arms, entropy 0.618 vs 0.616, corr +0.98 both); it is the
output state head, not the attention. WS-B is independent and still open.

**Evidence — "no attention" has already been tried.** The ISS-27 sweep (jobs 12976222-12976226,
`ISSUE-RECORD.md`) has two `align_weight=0` arms: `formal2` (no `time_embed`) corr +0.10 / near
0.001, and `teonly` (`time_embed` on) corr +0.04 / near 0.001 — both at chance. So plain CE does
**not** force alignment here, unlike NMT: the next position is largely predictable from the prefix
plus the difficulty (the audio-independent marginal, ISS-25), so the loss is satisfied without
reading the audio. The align loss is therefore not gratuitous; the mistake was its *form*, not its
existence. B5 is worth a try because the leak is a plausible part of why audio is unneeded, but
`formal2` had no `time_embed` at all and still failed, so **do not expect "just drop the loss" to
work.**

**Options (cheapest first).**

- **B1 — renormalise over the full memory.** Today `q = attn[:, :audio_len]` is an un-renormalised
  slice and the target sums to 1 over audio, so the CE minimum sets the audio mass to 1, i.e. forces
  the summaries to 0. Instead score the **full** attention vector (which already sums to 1) against a
  target that itself carries summary mass, e.g. `(1−ε)·Gaussian_on_audio +
  ε·uniform_over_summaries`; then using a summary is not a loss increase.
- **B2 — widen σ** 1.5 → 6–10 audio tokens (≈1–1.7 beats) so it is a soft prior, not a lock.
- **B3 — decay/drop `align_weight` after warm-up.** Schedule it down (e.g. linear 1.0 → 0 over
  steps 5k–15k, or 0 after a warm-up) so alignment is a scaffold that teaches the decoder where to
  look, after which the CE re-allocates attention (to summaries and wider context). Risk: with the
  leak still present, attention may drift back to uniform; pair with B4/B5 and gate on the probes.
- **B4 — replace the value target with a coverage/monotonic regulariser** (Tu et al. 2016; Raffel et
  al. 2017) once the spike is gone.
- **B5 — reduce the position leak:** drop or weaken `dec_inbar_pos` on the query (keep the coarse
  `dec_bar_pos`), or use it as a cross-attention *bias* rather than an additive input, and retrain
  with a much smaller `align_weight`. This is the NMT-like setup, but per the evidence above it is a
  **hypothesis**, not an expected quick win.

**Order.** B1+B2 first (one config change, current checkpoints still trainable); measure with the
probes; then B3/B4; B5 last and only as a fresh run.

**Acceptance.** `summary_mass > 0.05` in at least one decoder layer (now 0.000);
`probe_context` summary-mean ablation `mean KL > 1e-3` (now 0.000000); attention norm
entropy > 0.4 (now 0.23) while `near_mass` stays above chance; chart corr not worse; and the
mask-entropy/jack metrics not regressed.

## Workstream C — rhythm and onsets (third)

- **C1 — output onset prior: REJECTED.** The position CE is already a one-hot target at the true
  row, a strictly more informative signal about the same variable than a generic flux prior, so
  `onset_prior_loss` can only pull the position distribution toward the flux and away from the label.
  The data agree: human rows are ~random in that flux (`onset_pct` 0.49–0.52), and the run that
  isolated it (job 12990739, `configs/onset_ft.toml`, 3000 steps from `formal3`) had val loss
  1.13–1.15 vs formal3's 1.032 and acceptance corr +0.31 against the same-chart reference +0.55.
  `formal4` was deliberately staged without it. **Do not add it back.**
- **C2 — fine-resolution probe (decides the stride question).** On `dbg_ctrl`: (a) linear probe
  from encoder memory to the sub-token onset offset, and (b) teacher-forced position-head accuracy
  separated into 16th vs 24th rows. If a 16th and a 24th are linearly separable from the token
  features, keep stride 8 and rely on workstream A; if not, add a **parallel fine branch** (stride
  1–2 features concatenated into the token) rather than shrinking the main stem.
- **C3 — split-temperature decoding (cheap, testable now).** Sample the *position* head hotter than
  the *state* head (the development log's "sample the head hot and the states cooler"): this should
  add fine rows without the spurious chords an independent-column sampler makes at high T. Test
  directly on `dbg_ctrl` (add a state/position temperature split) and score the playtest 16th share
  and notes/row. Decode knob, no training run.

Workstream A is expected to help here too: when the state head stops over-chording, the same
star-rated density is spent on rows (rhythm) instead of simultaneous notes.

## Metrics and protocol

Every arm is scored with the same battery and never on the corr proxy alone:
`style_report.py` (mask_ent, notes/row, jack, subdivision mix, gap8, repeats) on the 30 paired
charts and the 5 difficulty-matched playtest songs; `audio_alignment_report.py` (corr, quiet
rows); `probe_attention.py` (entropy, near_mass, summary_mass) and `probe_context.py`;
`score_chart.py` for star rating so difficulty stays matched; and a blind listen of the 5
playtest songs.

## Risks

- The 625-way head may be data-hungry or miscalibrated; fall back to A1.
- Joint sampling must respect the open-hold transitions or it emits illegal holds; build the legal
  mask explicitly and unit-test it.
- Removing the alignment term without breaking the position leak can bring back the ISS-27
  near-uniform attention; keep the probe as the gate.
- The existing corr metric may not move; that is expected and is why selection is style + listening.

## Order of work

1. **A** — debug ablation first; promote to a full run only if the style metrics and a listen agree.
2. **B** — a second arm, in parallel if the queue allows; B1+B2 then B5.
3. **C** — after A lands, so rhythm is measured on the fixed state head.

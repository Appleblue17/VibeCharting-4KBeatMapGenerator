# Issue investigation and proposed fixes: difficulty drift and repetition loops

Status: **investigation complete; fixes specified, not implemented.** Implementation plan:
[PLAN-V4.md](PLAN-V4.md). **v4a implements Fix 1 (plan profile) only**; Fix 2 (unlikelihood) is
deferred to v4b, with its design and interface retained in section 7.

This document records the two failures that survived every configuration change so far, the
measurements that localise them, the literature that bears on them, and the two training-side
fixes we intend to implement. It is the reference for the v4 work.

## 1. Summary

The current model (v3 + 1500-step fine-tune) is close to Mapperatorinator on most songs but fails in
two repeatable ways:

| failure | worst measured case | root cause (measured) |
|---|---|---|
| difficulty drift | Heat Abnormal generated at **6.43★** against a human **2.50★**; 30-song mean signed star error **+0.74**, abs **0.95**, regression slope **1.64** | the model chooses row count **and** chord size per row with no sequence-level constraint; a scalar difficulty conditioning cannot express a per-section density/texture budget |
| repetition loop | Tenkai Rising: **96 identical `[0,1]` rows** (bars 101-107), then repeated `[2,3]` blocks to the end | token-level MLE has no term that prices "continue the state you were just in"; exposure bias then keeps the decoder in the high-probability previous state |

They are independent: fine-tuning can suppress the loop but moves the star rating at the same time
(arm A at step 750: max one-hand run 4.0 beats, but **7.24★**). Section 6 of [PLAN-V4.md](PLAN-V4.md)
turns these into acceptance gates.

## 2. Difficulty drift

### 2.1 Evidence

**Blind round 2, Heat Abnormal** (the same audio, same difficulty request):

| chart | stars | rows/bar | cells/row | notes/bar |
|---|---|---|---|---|
| ours | **6.43** | 9.5 | **2.08** | 19.8 |
| human | 2.50 | 8.0 | 1.22 | 9.8 |

The row count is close (9.5 vs 8.0). The excess is almost entirely **cells per row**: the model
puts a chord on many rows where the human puts a single note. That is not a density knob, it is the
row-by-chord allocation.

**30-song held-out audit (v3):**

| metric | value |
|---|---|
| mean signed star error | +0.74★ |
| mean absolute star error | 0.95★ |
| regression slope (generated vs human) | 1.64 |
| one-hand-only run, mean / max | 8.25 / 68.2 beats |
| songs with a one-hand run > 8 beats | 9 / 30 |
| rows/bar sd | 5.21 |
| jack fraction | 0.111 |

The slope is the important number: it is not a constant offset, it is **amplification**. Easy songs
are over-chorded a little, hard songs a lot.

**Density is necessary but not sufficient.** Regressing generated stars on generated density over
the 30 songs:

| predictor | R² | residual sd |
|---|---|---|
| density (notes/s) alone | 0.62 | 0.87★ |
| density + cells/row | 0.66 | - |
| absolute error > 1★ | - | 20.4% of songs |

So matching density would remove roughly a third of the variance; the rest is texture (chord shape,
hand balance, jack rate). This is why "just add a density knob" is not a fix.

### 2.2 Mechanism

1. **The conditioning is one scalar for the whole song.** `self.diff(difficulty)` adds the same
   vector to every encoder token and every decoder row. It can move the global mean, not the shape.
   The v3 data recipe widened the *training* difficulty distribution (reweight rate 0.3), which
   raises mean density at high `d` but also lets high-`d` texture leak into low-`d` charts.
2. **The loss is per token, so row count and chord size are separate unconstrained decisions.** The
   position head decides *where* rows go; the state head decides *how many columns* are active. Two
   different charts with the same notes/bar can differ by 2★ purely from how the notes are grouped
   into rows.
3. **No sequence-level statistic is ever supervised.** The chart loss never sees `rows/bar`,
   `cells/row`, or `hold fraction`; the only sequence-level auxiliary (`bar_count_out`,
   `aux_weight`) predicts `log1p(notes in bar)` from a pooled bar summary, which is a mean over the
   bar and cannot represent "4 rows of chords" vs "8 rows of singles".
4. **Fine-tuning moves the basin, not the mechanism.** The joint head and the 1500-step fine-tunes
   changed the sampled chord distribution substantially (jack 0.111 → 0.069) but the star slope
   stayed above 1 and Heat stayed over 6★.

## 3. Repetition loops

### 3.1 Evidence

**Tenkai Rising, ours:** bars 101-107 are **96 consecutive identical `[0,1]` rows** (both
left-hand columns held/tapped on every row), followed by repeated `[2,3]` blocks until the end.
The human and Mapperatorinator charts contain no run remotely that long.

**Human corpus baseline (206 human charts, identical-row runs):**

| statistic | value |
|---|---|
| median run | 3 rows |
| p99 run | 14 rows |
| max run | 24 rows |
| share of runs longer than 8 | 2.9% |

A 96-row run is outside the human corpus by 4×. It is **generated, not learned**.

**Decoding is not the cause.** Greedy collapses to a template (ISS-02), but sampling at T=1.0
still loops, and the same checkpoint produces normal runs on other songs. The loop is a property of
the state distribution given an already-repetitive prefix.

**The joint head helped but did not remove it.** WS-A switched from four independent 5-way
softmaxes to one 5^4-way softmax and cut the sampled jack rate from 0.151 to 0.036 (human 0.032).
That fixed *chord-shape* sampling. It did not add any penalty on *continuing the same state*.

**Suppressing it by fine-tuning costs difficulty.** Arm A at step 750 has max one-hand run 4.0 beats
(the loop is gone) but the Shoujo A chart rates **7.24★**. The loop and the star rating are coupled
through the same weights; a fine-tune trades one for the other.

### 3.2 Mechanism

1. **MLE has no negative signal.** `L = -log p(y*)` only raises the human target. When the target
   is ambiguous, probability mass can stay on a degenerate continuation, and nothing in the loss
   notices that the continuation has repeated 96 times.
2. **Exposure bias compounds it.** After the first few repeats the prefix is off-distribution; the
   decoder's state distribution flattens, and the previous state (which is always a legal, common
   state) remains the highest-probability choice. This is the classic exposure-bias loop
   ([Scheduled Sampling](https://arxiv.org/abs/1506.03099)), not a single bad argmax.
3. **The loop is in the state head, not the position head.** Rows keep advancing on the grid; what
   repeats is the joint state. So the natural place to intervene is `p(s_t | prefix)`, the 625-way
   joint distribution.
4. **Inference penalties are the wrong layer.** A repetition penalty or no-repeat n-gram would also
   suppress legitimate jacks and ostinato patterns (human charts have runs up to 24); it treats the
   symptom and is song-dependent. The training signal can be conditioned on "the human did not
   repeat here", which an inference rule cannot.

## 4. Why the fix must be training-side

| approach | where | what it can express | why not chosen as the primary fix |
|---|---|---|---|
| repetition penalty / no-repeat n-gram | inference | "do not repeat the last state" unconditionally | suppresses real jacks; needs per-song tuning; user preference is a training fix |
| logit bias on density | inference | a global density scale | cannot fix per-section allocation |
| classifier-free guidance | inference | stronger conditioning | a knob on the same learnt distribution; useful as a diagnostic only |
| **plan profile + extra loss** | training | per-window density/texture budget | chosen |
| **unlikelihood on the repeated state** | training | "the human did not repeat here" as a negative target | chosen |
| sequence-level RL (MIXER / MRT) | training | any sequence reward | the general form, but expensive and high-variance; the two above are the cheap surrogates |

## 5. Literature

Annotated, limited to what actually bears on these two failures.

| paper | idea | relevance to us |
|---|---|---|
| [Plan-and-Write](https://arxiv.org/abs/1811.05701) (Yao et al., AAAI 2019) | generate a plan (keyword sequence) first, then condition generation on it; mix the gold plan during training and the predicted plan at inference | the template for the profile head and for plan teacher forcing |
| [FIGARO](https://arxiv.org/abs/2201.10936) (von Rütte et al., ICLR 2022) | fine-grained attribute control via a dedicated condition encoder; attributes are global, not per-section | shows attribute conditioning works, but a single global attribute cannot express section-level density; motivates a *windowed* profile instead of one vector |
| [Music ControlNet](https://arxiv.org/abs/2311.07069) (Wu et al., 2023) | time-varying control signals (e.g. per-segment energy) injected into a diffusion model | supports per-window conditioning as the right granularity for "loud chorus vs quiet intro" |
| [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620) (Thickstun et al., 2023) | infilling / planning future events rather than pure left-to-right | independent evidence that sequence-level planning reduces exposure-bias artefacts |
| [Music Transformer](https://arxiv.org/abs/1809.04281) (Huang et al., ICLR 2019) | long-range structure in symbolic music | the encoder already has ±30 s range in v3; the missing piece is a *target*, not capacity |
| [Scheduled Sampling](https://arxiv.org/abs/1506.03099) (Bengio et al., 2015) | train on model-generated prefixes to reduce exposure bias | the plan teacher-forcing schedule and the "predict, don't always feed gold" rule follow this |
| [MIXER](https://arxiv.org/abs/1511.06732) (Ranzato et al., ICLR 2016) | sequence-level training with REINFORCE | the general solution; high variance, needs a reward model — deferred |
| [MRT](https://arxiv.org/abs/1512.02433) (Shen et al., 2016) | minimum risk training on sentence-level metrics | same family; deferred |
| [Unlikelihood Training](https://arxiv.org/abs/1908.04319) (Welleck et al., ICLR 2020) | add `-log(1 - p(c))` for a set of negative candidates, with the target likelihood term unchanged | the direct fix for the loop; we adapt the candidate set to "the state the human just left" |
| [CTRL](https://arxiv.org/abs/1909.05858) (Keskar et al., 2019) | inference-time repetition penalty | the symptom-level baseline we are replacing; useful only as a diagnostic |
| [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (Holtzman et al., ICLR 2020) | maximisation decoding produces dull/looping text; sampling alone does not fix the distribution | explains why T=1.0 still loops: the problem is the distribution, not the decoder rule |
| [Classifier-Free Guidance](https://arxiv.org/abs/2207.12598) (Ho & Salimans, 2022) | trade sample fidelity against conditioning strength at inference | optional diagnostic for the profile conditioning; not a training fix |
| [Pop Music Transformer](https://arxiv.org/abs/2002.00212) (Huang & Yang, 2020) | REMI-style bar/position tokens; structure tokens improve long-range coherence | our BAR/POS schema already follows this; it does not by itself constrain density |

## 6. Fix 1: plan-then-write with a windowed profile

### 6.1 Definition

For each window of `W` bars (default 8), compute three statistics from the human chart:

```
rows_per_bar   = (# POS rows in the window) / (# content bars in the window)
cells_per_row  = (# non-NONE cells on POS rows) / (# POS rows)          (0 if no POS rows)
hold_fraction  = (# cells in {HOLD_HEAD, HOLD_BODY, HOLD_TAIL}) / (# non-NONE cells)
```

and normalise them to O(1):

```
p_1 = log1p(rows_per_bar) / 3.0
p_2 = log1p(cells_per_row) / 1.0
p_3 = hold_fraction
P   = (p_1, p_2, p_3) in R^3
```

The scale constants are approximate corpus scales; the head learns the inverse mapping, and the
loss is Huber, so the exact constants only set the loss balance.

The profile is a **training target**, not an input. At inference it is not supplied by a human.

### 6.2 Architecture

The predictor is a head on the existing encoder, trained jointly with everything else:

```
memory = encoder(mel, d)                       # [T_audio, d_model]
h_w    = mean-pool memory over window w's audio-token span
P_hat  = MLP(h_w)                              # [3], W windows
```

- The window-to-token span is the same `bar_slots // conv_stride` arithmetic that
  `_band_centers` and ISS-03 already use, so it is correct under meter changes and truncated bars.
- `encode()` already adds `self.diff(difficulty)` to every token, so `h_w` contains the
  difficulty condition; no separate embedding is needed.
- The head is `Linear(d_model, d_model // 2) → GELU → Linear(d_model // 2, 3)`.

So yes: **the profile predictor is part of the transformer** (an encoder head trained end-to-end);
the profile *values* are data labels, not parameters. A separate autoregressive planner is not
needed for v4 and would add a second failure surface.

### 6.3 Losses

Mandatory regression loss:

```
L_plan = (1/W) * sum_w Huber( P_hat[w] - P[w] )
L      = L_chart + lambda_plan * L_plan
```

Optional differentiable moment matching (add only after the basic version works):

```
L_match = sum_w [ (E[rows_w] - P[w,0])^2 + (E[cells_w] - P[w,1])^2 ]
```

where `E[rows_w]` is the sum of the position head's row probabilities over the window and
`E[cells_w]` is the sum of the state head's expected active columns over the window's rows. Both
are differentiable, so this loss teaches the decoder to *realise* the plan, not just the encoder to
predict it. It couples the two heads more tightly, hence the staging.

### 6.4 Conditioning the decoder

For a query row in bar `b`, add the projected profile of window `b // W`:

```
x_t += W_plan * P_hat[b // W]
```

`W_plan` is **zero-initialised**, so at step 0 the v3 function is unchanged and the plan head can
be warm-started from a v3 checkpoint without perturbing the chart distribution.

### 6.5 Teacher forcing and the inference distribution

If the decoder always sees the gold `P`, it can ignore the audio and trust the plan; at inference
the predicted plan is imperfect. Two guards, both standard:

- **Plan teacher forcing schedule**: for the first `plan_teacher_steps` (default 300) use the gold
  `P`; afterwards use `P_hat`. This is the Plan-and-Write regime.
- **Plan dropout**: with probability `plan_dropout` (default 0.1) zero the plan vector for the whole
  example, so the decoder keeps its audio-only path alive.

### 6.6 Expected effect and risks

- Heat's failure is `cells/row 2.08 vs 1.22`. A per-window plan target of about 1.2 makes 2.08 a
  losing strategy, both through `L_plan` (encoder) and through conditioning (decoder).
- The per-window profile captures loud/quiet sections, which a single mean cannot.
- Risk: an inaccurate plan head becomes a bottle-neck. Mitigation: `L_plan` is trained on all
  windows (including silent ones), the plan is a small 3-vector (not a hard constraint), and plan
  dropout keeps the audio path.
- Risk: the plan loss and the chart loss disagree on a specific row. Mitigation: `lambda_plan`
  is moderate (default 1.0 against a chart loss of ~1.0, with Huber on O(1) values, so the
  gradient contribution is bounded).

## 7. Fix 2: unlikelihood training on the repeated state

### 7.1 Data and candidate set

Same human charts, same teacher-forced prefixes, no extra data. Let `s_t ∈ {0..624}` be the joint
4-column state at POS row `t`, and define

```
N_t = { s_{t-1} }   if rows t-1 and t are both POS and s_t != s_{t-1}
N_t = {}            otherwise
```

When the human **did** repeat (`s_t == s_{t-1}`), there is no negative term, so real jacks are not
suppressed. Only "keep the state the human just left" is penalised.

Optional long-loop filter `min_run` (default 2; 1 means no filter): apply the term
only when the human's run ending at `t-1` already lasted at least `min_run` rows. This avoids
penalising ordinary one- or two-row jacks, which are common and legitimate, and targets the
unbounded runs we actually see.

We deliberately do **not** penalise repeated *positions* or repeated *(state, position)* patterns:
ostinato and repeated 8th patterns are normal in the human corpus (median run 3, p99 14), and the
Tenkai failure is the state head continuing a two-key jack, not a rhythmic pattern.

### 7.2 Loss

```
L_MLE = -(1/T) * sum_t log p_theta(s_t | x_t)

L_UL  = -(1/T) * sum_t sum_{c in N_t} log( 1 - p_theta(c | x_t) )

L     = L_MLE + alpha * L_UL
```

where `L_MLE` in the total is the full chart loss (structural + position + state CE).
`p_theta(c | x_t)` is the 625-way joint softmax at row `t`. Numerically
`log1p(-p.clamp(max=1-1e-6))`, and `alpha` ramps from 0 over the first `ul_warmup` steps.

In code this is a gather from `softmax(state_logits[is_pos])` at the shifted joint index; see
`joint_state_index_tensor` in `src/vc4k/model.py` and the state branch of `batch_loss` in
`src/vc4k/train.py`.

### 7.3 Math

For a single candidate `c`, `L_c = -log(1 - p_c)` is the negative log-likelihood of the event
"the model does not emit `c`" under a Bernoulli with probability `p_c`. It is convex in `p_c`,
minimised at `p_c = 0`, and diverges as `p_c → 1` — so it is strongest exactly on the confident
repetition that causes the loop.

Gradient with respect to the logits `z_j`:

```
dL_c/dp_c = 1 / (1 - p_c)
dp_c/dz_j = p_c (delta_{cj} - p_j)

dL_c/dz_j = p_c (delta_{cj} - p_j) / (1 - p_c)

j = c :  + p_c                    -> gradient descent lowers z_c
j != c:  - p_c p_j / (1 - p_c)    -> raises every other logit
```

So each application takes mass away from the repeated state and redistributes it over the
alternatives, while the MLE term keeps pushing up the human target. When `s_t != s_{t-1}` (the only
case the term fires), the two terms never compete for the same token.

Why MLE alone cannot do this: it only raises the target; if the target is ambiguous, mass can stay
on the degenerate continuation. Unlikelihood supplies the missing **negative** signal at token
level, without a reward model or sampling. [Welleck et al.](https://arxiv.org/abs/1908.04319) show
it reduces repetition while preserving likelihood; [CTRL](https://arxiv.org/abs/1909.05858) is the
inference-time approximation of the same objective.

### 7.4 Variants

| variant | negative set | property |
|---|---|---|
| target-prefix (chosen) | `s_{t-1}` from the human chart | stable, no extra sampling, targets "continue after a repeat" |
| model-sampled | the state the model actually sampled, if it repeats and differs from the target | closer to Welleck's original, targets the model's own errors, adds sampling variance |
| long-loop filter | target-prefix + `min_run >= k` | avoids suppressing short jacks; recommended for the first run |

### 7.5 Expected effect and risks

- Directly lowers the conditional mass of the previous state at exactly the rows where the human
  moved on; the Tenkai loop needs the model to leave `[0,1]` after a handful of rows, which is what
  the long-loop filter teaches.
- Risk: too-large `alpha` suppresses legitimate jacks and chord repetition. Gate on jack fraction
  and rep25/rep50 staying inside the human interquartile range.
- Risk: the term is per row, so a loop can migrate to a different state. The gate is the max
  identical-row run, not just the jack rate.
- It does not fix difficulty drift; that is Fix 1. The two are complementary: `L_plan` controls
  the sequence-level density/texture budget, `L_UL` controls repetition, `L_MLE` controls local
  fluency.

## 8. What is deliberately not done

- **No inference-side constraints** (no repetition penalty, no density clamp) as the fix. They stay
  available as diagnostics; the user asked for training-side mechanisms.
- **No RL / MIXER / MRT in v4.** They generalise both fixes (a reward of `|star error| + max
  one-hand run`) but need a reward model, sampling and variance control; the two losses above are
  the cheap surrogates. Revisit only if the gates fail.
- **No global style conditioning** (mapper ID, descriptors). The user deferred style adaptation;
  the base model should be style-neutral.
- **No separate planner transformer.** An encoder head is enough for a 3-vector plan and has one
  fewer failure surface; PLOT a bigger planner only if `L_plan` plateaus high.

## 9. References

- Yao et al., *Plan-and-Write: Towards Better Automatic Storytelling*, AAAI 2019.
  https://arxiv.org/abs/1811.05701
- von Rütte et al., *FIGARO: Generating Symbolic Music with Fine-Grained Artistic Control*, ICLR
  2022. https://arxiv.org/abs/2201.10936
- Wu et al., *Music ControlNet: Multiple Time-varying Controls for Music Generation*, 2023.
  https://arxiv.org/abs/2311.07069
- Thickstun et al., *Anticipatory Music Transformer*, 2023. https://arxiv.org/abs/2306.08620
- Huang et al., *Music Transformer*, ICLR 2019. https://arxiv.org/abs/1809.04281
- Bengio et al., *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks*, 2015.
  https://arxiv.org/abs/1506.03099
- Ranzato et al., *Sequence Level Training with Recurrent Neural Networks*, ICLR 2016.
  https://arxiv.org/abs/1511.06732
- Shen et al., *Minimum Risk Training for Neural Machine Translation*, 2016.
  https://arxiv.org/abs/1512.02433
- Welleck et al., *Consistency of a Recurrent Language Model With Respect to Incomplete Decoding*,
  ICLR 2020. https://arxiv.org/abs/1908.04319
- Keskar et al., *CTRL: A Conditional Transformer Language Model for Controllable Generation*, 2019.
  https://arxiv.org/abs/1909.05858
- Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020.
  https://arxiv.org/abs/1904.09751
- Ho & Salimans, *Classifier-Free Diffusion Guidance*, 2022. https://arxiv.org/abs/2207.12598
- Huang & Yang, *Pop Music Transformer*, ACM MM 2020. https://arxiv.org/abs/2002.00212

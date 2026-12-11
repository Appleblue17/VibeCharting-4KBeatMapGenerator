# v5 plan: style-conditioned, window-plan chart generator

Status: **implemented; v5 stage2 is the production model (2026-12-11).** This document is the
design proposal and is kept as history. The authoritative implementation summary is
[../ARCHITECTURE.md](../ARCHITECTURE.md); results are in [`EXPERIMENTS.md`](EXPERIMENTS.md) and
[`EVALUATION.md`](EVALUATION.md).

Deviations from this proposal, decided by the experiments:

- the actual plan has **6 channels** (rows, cells, hold, jack, min gap, abrupt max), computed on
  **non-overlapping** 8-bar windows, not the 7-channel / 4-bar-overlap draft below;
- training used **1,854 charts** (1,500 with MSD labels), not the full 16k corpus;
- stage 3 (DAgger + contrastive repetition) was run and **rejected** because it collapsed hold;
  the production checkpoint is stage 2;
- style control is only partially usable: Jumpstream and JackSpeed work across songs; the other
  five dimensions do not meet the controllability gate.

Experimental results and reproduction commands: [`EXPERIMENTS.md`](EXPERIMENTS.md).

## 1. Goal

v5 has two user-facing controls and one internal control:

1. **Global style** — the user can set any subset of the seven MSD style dimensions
   (Stream, Jumpstream, Handstream, Stamina, JackSpeed, Chordjack, Technical). `Overall`
   remains the difficulty/star control, so the user-facing 8D vector maps to
   `difficulty = Overall` plus `style = the other 7 dims`.
2. **Partial style** — any of the seven dims may be blank (`None`), not zero. The model
   must generate sensibly with any mask pattern.
3. **Window plan** — an internal, 8-bar local plan controls density, chord size, holds,
   jack rate, min gap, and abrupt-jack intensity. It is the mechanism that gives the
   decoder local authority instead of only a global style vector.

The target is not just a better star number. v5 must demonstrate **causal control**:
changing a style dim or a window-plan channel must change the generated chart in the
requested direction without breaking loops or hold behaviour.

## 2. Why not another MSD auxiliary head

The v4a23 experiment (1,499 teacher charts, 600 steps, `msd_weight=0.1`, 8D residual
targets) failed:

- The head learned `Overall` (r = 0.966) but its predictions were compressed
  (std 0.25 against target 1.0).
- The other seven residual dims were not learnable from pooled encoder memory
  (r <= 0.32).
- Generation degraded: star signed +0.50 vs -0.06, abs 0.79 vs 0.46,
  `ident_run` max 25.7 vs 6.3.

The lesson is structural: a chart-level pooled target cannot assign credit to the few
bars that cause an abrupt jack, and a prediction head is not used by the decoder at
inference. v5 therefore uses **conditioning plus local window targets**, not a pooled
auxiliary loss.

## 3. Model

### 3.1 Backbone

Keep the v2/v3 backbone: CNN stem over mel, banded encoder, banded causal decoder,
RoPE, 6+6 layers, joint 5^4 state head, whole-song decode. Warm start from
`v4a21_census400_step450.pt` (the best plan-free checkpoint), not from blank weights.

Reason: loop behaviour and star slope are hard-won; v5 changes conditioning, not the
base representation. New modules are zero-initialised so step 0 is close to v4a21.
If a legacy-bias check is needed, run one short from-scratch v3 control as an ablation,
not as the main line.

Reset the old plan modules (`plan_out`, `plan_proj`, plan head) when loading; their
authority was already shown to be weak.

### 3.2 Global style conditioning

Input:

```text
style: [v_0 ... v_6]   # standardized, may contain None
mask:  [m_0 ... m_6]   # 1 = present, 0 = blank
```

Encoder:

```text
e_i = value_embed_i(v_i) if m_i else unknown_embed_i
s   = MLP(concat(e_0..e_6, m_0..m_6))
```

Inject `s` into every decoder block with FiLM/AdaLN:

```text
gamma_l, beta_l = MLP_l(s)
h = gamma_l * LN(h) + beta_l
```

Zero-initialise the last linear layer of each FiLM MLP: `gamma = 1`, `beta = 0` at
step 0. Training uses dimension dropout (each dim independently blanked with
probability 0.2-0.3) and whole-vector dropout (0.1). This teaches all subset patterns
and enables classifier-free guidance (CFG) at inference.

`Overall` is not part of the style MLP. It is normalized and fed through the existing
difficulty embedding, so style and difficulty do not fight for the same channel.

### 3.3 Window plan

Window size `W = 8` bars, stride 4 bars (50% overlap). For every window `w` compute
teacher features directly from the human chart:

```text
d_w  notes / bar
r_w  rows / bar
c_w  cells / row
h_w  hold fraction
j_w  short-gap same-column jack rate
g_w  min gap between same-column notes
a_w  abrupt_max: local jack density minus surrounding median
```

These are cheap and can be computed for all 16k charts. The plan head predicts the
same vector from encoder memory; a small window transformer (2 layers, local attention
over +/-2 windows) turns the per-window vectors into `z_w`.

Inject `z_w` into the decoder by both:

1. cross-attention to the current and neighbouring window tokens; and
2. per-layer FiLM/AdaLN, with linear blending where overlapping windows meet.

The decoder must see the plan at every step, not only at the decoder input.

### 3.4 What is deliberately not added

- **No boundary loss.** Adjacent-section density continuity is learned from human
  charts, not imposed by a hand-written smoothness term. Boundary deltas are logged as
  diagnostics only.
- **No pooled MSD auxiliary head.** The style branch is a conditioning path, not a
  prediction loss on the encoder.
- **No inference-time plan post-smoothing** in the first version. If the model learns
  continuity, post-smoothing hides whether it did.

## 4. Data

| Item | Current | Needed for v5 |
| --- | --- | --- |
| Human charts | ~16.3k, 30 held-out sets | same split |
| MSD 8D labels | 1,500 charts | 1,500 for the first controllability gate; expand to 16k only if the gate passes |
| Window features | not stored | compute for all 16k charts (cheap) |
| Mel cache | available | same |
| Teacher audio | not required | `find_charts(require_audio=False)` already supported |

MSD labels are normalized per dimension with robust statistics. Style masks are
generated on the fly; do not materialize a fixed mask per chart.

## 5. Training stages

### Stage 0 — data preparation

- Compute window features for all non-held-out charts.
- Keep 1,500 MSD labels; add a manifest of song -> 7D style + Overall.
- Add style masks and normalization statistics to the checkpoint config.
- Gate: no missing window features, no NaN, held-out sets untouched.

### Stage 1 — base + conditioning pretrain

Warm start from v4a21 step450. Add style FiLM, plan head, and window transformer;
reset old plan weights; zero-init new FiLM gates.

**1a. Plan warmup (frozen backbone).** Freeze encoder/decoder; train only the window
plan head on teacher window features for ~1k steps. Goal: plan accuracy before the
decoder depends on it.

**1b. Joint pretrain.** Unfreeze encoder/decoder (encoder at slow LR). Use:

- all 16k charts for CE, plan, and alignment losses;
- the 1,500 MSD charts additionally provide style labels;
- teacher plan for the decoder, with plan dropout;
- style dimension/whole-vector dropout.

Attention alignment loss is active here (see section 6).

Gate G1 (pretraining gate, not a loop gate): teacher-forced CE / rows/bar / cells/row
must not be catastrophic; generated 15-song/3-seed star should be signed near zero,
abs within roughly 0.1 of v4a21, with no `|err|>2`; n-gram/tandem repetition warnings
must not increase. `ident_run`, one-hand and hold may regress at this stage and are
recorded as Stage 3 targets; only catastrophic degeneration (e.g. 2x base `ident_run`
or >32) blocks Stage 2.

### Stage 2 — plan authority

Goal: prove the decoder follows the plan before spending compute on DAgger.

- Replace teacher plan with predicted plan on a growing fraction of steps
  (scheduled sampling, 0 -> 0.5).
- Optionally add a small plan-match/level loss only after the causal probe passes.
- Run the authority probe: predicted vs zero vs oracle plan on the same checkpoint,
  same seed, same songs.

Gate G2:

- `predicted` and `zero` must produce different rows/bar and cells/row;
- produced/plan tracking must move toward 1.0;
- star and `ident_run` must not regress.

If G2 fails, do not start DAgger. Diagnose injection strength, plan accuracy, or
gradient flow first.

### Stage 3 — DAgger + contrast post-training

Only after G2 passes.

- Generate 1k fresh prefixes from the current v5 policy.
- DAgger with loop cuts (before/entry/inside/after), 6 cuts per song.
- Contrastive repetition weight 0.2-0.5; 10% loop-prefix oversampling.
- Keep style/plan dropout and CFG training.
- 4k-8k steps, `self-prob=0.5`, `accum=4`.

Gate G3: 15-song/3-seed star/abs/slope, `ident_run`, top-16 warnings, hold, one-hand,
and the style sweep. Only then consider the 30-song audit.

### Stage 4 — optional scaling

- Expand MSD labels from 1,500 to 16k only if the style sweep is monotonic.
- Optional Mapperatorinator pseudo-label augmentation, filtered by local metrics and
  mixed at low weight. This is data augmentation, not true logit distillation unless
  the teacher exposes next-token probabilities.
- Human/blind evaluation against v4a15 and Mapperatorinator.

## 6. Attention alignment loss schedule

The alignment loss was useful, but it must not dominate the main CE late in training.
Default: linear decay to zero over the first `align_decay_steps` of Stage 1.

```text
align_weight(t) = align_start * max(0, 1 - t / align_decay_steps)
```

Defaults: `align_start = 0.1`, `align_decay_steps = 2000` (or 25% of Stage 1,
whichever is smaller). It applies to teacher-forced examples only. After decay it is
zero; Stage 2/3 do not re-enable it unless a short re-warmup is explicitly tested.

Alternative if linear decay is too slow: a hard threshold (`t < align_stop_step`).
Implement both as config fields so the schedule is reproducible:

```text
align_start, align_decay_steps, align_stop_step
```

## 7. Mechanism schedule

| Mechanism | Stage | Notes |
| --- | --- | --- |
| star/difficulty conditioning | 1 | existing path |
| style FiLM/AdaLN + mask | 1 | zero-init, dimension and vector dropout |
| window plan head | 1a | frozen backbone warmup |
| window transformer | 1b | overlap + local attention |
| plan injection (cross-attn + FiLM) | 1b | every decoder layer |
| attention alignment loss | 1b | decays to zero; teacher-forced only |
| teacher plan -> predicted plan | 2 | scheduled sampling |
| plan-match/level loss | 2 | only after causal probe |
| DAgger | 3 | after G2 |
| contrastive repetition | 3 | loop cuts, 0.2-0.5 |
| style/plan dropout + CFG | 1/3 train, inference | CFG at generation |
| hold/start guard | inference | no training change |
| Mapperatorinator distillation | 4 optional | logits first, else pseudo-labels |

## 8. Gates and metrics

### G1 — no regression

- teacher-forced CE, rows/bar, cells/row
- 15-song/3-seed star signed/abs/slope
- `ident_run` max, 0 pattern warnings
- hold, one-hand, density_sd

### G2 — plan authority

- predicted vs zero vs oracle: rows/bar, cells/row, notes
- produced/plan tracking ratio and slope
- star/ident not worse than G1

### G3 — controllability and local texture

**Difficulty/global**

- rosu star signed/abs/slope/corr, `|err|>1/>2`
- Etterna Overall

**Loop/pattern**

- `ident_run` max/mean, top-16 count/coverage, tandem loops, warnings

**Local texture**

- notes, rows/bar, cells/row, jack, hold, one_hand, density_sd
- adjacent-window density delta `|d_w - d_{w+1}|` distribution vs human p95/p99
- `abrupt_max`, `min_gap`, short-window jack rate
- row-audio / onset alignment

**Controllability**

- same song/seed, input dim swept -2sigma -> +2sigma: generated Etterna dim must move
  monotonically and with a plausible effect size; star/notes/ident must not collapse.
- partial masks: only JackSpeed, only Chordjack, all blank, random subsets.
- CFG scale sweep: control strength should be monotonic.

### Reporting

Always report all three seeds and the seed variance. A single good seed is not evidence.

## 9. Open questions and risks

- Is 1,500 MSD labels enough to learn style control? G3 is the test; expand only on pass.
- Will the decoder actually follow the window plan? G2 is the hard stop.
- Does the window transformer learn density continuity without a boundary loss? This is
  an explicit bet; if adjacent density deltas remain worse than human p95, diagnose
  data/conditioning before adding a loss.
- Does warm start preserve loop behaviour? G1 checks it.
- Does style conditioning collapse to Overall/difficulty? Masked-dimension sweeps and
  CFG sweeps check it.

## 10. Literature notes

- **TCP: Time-based Chart Partitioning** (Hanzen et al., AIIDE 2025) — direct support
  for time-window local coherence in osu!mania. [paper](https://ojs.aaai.org/index.php/AIIDE/article/view/36808)
- **Music ControlNet** (TASLP 2024) — time-varying, partial-duration control.
  [DOI](https://doi.org/10.1109/TASLP.2024.3399026)
- **MusicWeaver** (arXiv 2025) — global/local tokens with FiLM injection.
  [arXiv](https://arxiv.org/abs/2509.21714)
- **FiLM** (Perez et al., 2018) — feature-wise conditioning.
  [arXiv](https://arxiv.org/abs/1709.07871)
- **DiT / adaLN** (Peebles & Xie, 2023) — conditional transformer modulation.
  [arXiv](https://arxiv.org/abs/2212.09748)
- **AutoOsu** (Lee & Jeong, ISMIR 2023 LBD) — difficulty-conditioned chart baseline.
  [ISMIR](https://ismir2023program.ismir.net/lbd_319.html)
- **FumenLab** and **DOSU** (MIREX 2026 system reports) — plan/difficulty-conditioned
  chart generation; lower evidence level than peer-reviewed papers.

Per-window jack conditioning itself has no direct osu!mania paper; it is a transfer of
the time-window and time-varying-control ideas above, and must be validated by G2/G3.

# Issues & Solutions Record

> This document is a record of the issues encountered during the development of the project and the solutions implemented to address them. It serves as a reference for future development and maintenance of the project.

Written for two audiences: the next developer (so the same bug is not re-found), and report writing (each entry is
a self-contained problem -> evidence -> cause -> fix paragraph).

## Status legend

| Status | Meaning |
|---|---|
| **Fixed** | Root cause removed; a test or measurement pins it. |
| **Mitigated** | Symptom removed by a guard, root cause still open. |
| **Open** | Diagnosed with evidence; fix designed but not landed. |
| **Retracted** | An earlier conclusion was wrong; record what actually happened. |

## Index

| ID | Area | One-line | Status |
|---|---|---|---|
| [ISS-01](#iss-01) | Schema | EOS made chart length a generated token; it failed, so length is now external | Fixed |
| [ISS-02](#iss-02) | Decoding | Greedy collapses to a coarse-grid metronome | Open |
| [ISS-03](#iss-03) | Encoder | Encoder silently dropped every per-bar summary for ~8% of charts | Fixed |
| [ISS-04](#iss-04) | Decoding | POS mask used one meter for the whole song | Fixed |
| [ISS-05](#iss-05) | Decoding | `generate(max_steps=...)` could index past `dec_pos` | Fixed |
| [ISS-06](#iss-06) | Training | `compute_class_weights` pinned the wrong index after EOS removal | Fixed |
| [ISS-07](#iss-07) | Schema | Naive EOS removal left the last bar unterminated | Fixed |
| [ISS-08](#iss-08) | Training | Unweighted CE collapses both heads to the majority class | Open |
| [ISS-09](#iss-09) | Decoding | Decoder could emit illegal keys / non-monotonic rows | Fixed |
| [ISS-10](#iss-10) | Data | Training and inference spanned different audio (trailing silence) | Fixed |
| [ISS-11](#iss-11) | Training | Weighted-CE ablation was confounded by the EOS contract | Retracted |
| [ISS-12](#iss-12) | Evaluation | Eval visited examples in sorted order (2-song "0.4490") | Fixed |
| [ISS-13](#iss-13) | Analysis | "One-step, not the decode" was only half right | Retracted |
| [ISS-14](#iss-14) | Rendering | Legality mask surfaced microscopic holds | Mitigated |
| [ISS-15](#iss-15) | Conditioning | Model under-uses audio and over-uses the difficulty scalar | Open |
| [ISS-16](#iss-16) | Model | Shared state embedding hid per-column identity | Fixed |
| [ISS-17](#iss-17) | Config | `stem_strides` silently overrides `conv_stride` | Documented |
| [ISS-18](#iss-18) | Ops | Shell `while read` over a file corrupted sample folder names | Fixed |
| [ISS-19](#iss-19) | Ops | Shared disk 95% full -> `--cached-only` | Worked around |
| [ISS-20](#iss-20) | Ops | `rsync.sh` needs an explicit remote spec; venv path | Fixed |
| [ISS-21](#iss-21) | Evaluation | event-F1 understates rhythm; add a row-onset metric | Fixed |
| [ISS-22](#iss-22) | Decoding | Cached decoder ignored `difficulty_in_decoder`; distorted every encoder-only model | Fixed |
| [ISS-23](#iss-23) | Objective | Audio onset alignment is not rewarded; auxiliary designed, postponed | Open |
| [ISS-24](#iss-24) | Scaling | 40x data + 33x steps did not lift the onset metric; the objective is the limit | Open |
| [ISS-25](#iss-25) | Objective | Generated row placement is essentially uncorrelated with the music | Mitigated |
| [ISS-26](#iss-26) | Model | Framework review: no plumbing bug; temporal-resolution and decoder-position gaps | Partially fixed |
| [ISS-27](#iss-27) | Attention | Cross-attention is near-uniform and unaligned with the music | Fixed |

---

<a id="iss-01"></a>
## ISS-01 - EOS made chart length a generated token, and it failed

**Symptom.** With an `{BAR, POS_p, EOS}` head, models trained with class weighting emitted EOS after 3-35% of the
bars (premature stop); the unweighted baseline never emitted EOS at all and simply ran to the bar cap.

**Evidence.** Loss-weighting round 2 (jobs 12957062/3/4): baseline EOS-per-song 0/6; state-weighted 4/6; both-weighted
6/6, with generated bars 62% / 6% / 3% of reference. The follow-up "fixed-length decode test" (job 12957692) masked
EOS until `n_bars` and recovered the weighted arms 20-180x, confirming EOS was the blocker, not the weighting.

**Root cause.** Chart length is *given*: the audio length and the timing schedule determine it. Modelling it as a
1-token-per-song stop event makes it the rarest class in the corpus, so (a) any class weighting up-weights it massively
and the model learns to stop immediately, and (b) unweighted CE never learns to emit it at all. Both failure modes are
artifacts of putting length into the token stream.

**Resolution.** Remove EOS. The head is `{BAR, POS_p}` only (`HEAD_BAR = 0`, `HEAD_POS_BASE = 1`, vocab 769).
Training targets append a **closing BAR** (see ISS-07); `generate(bars=N)` emits N content bars and then the closing
BAR, and stops. Length is supplied externally at inference. Commit `e1da60b`.

**Files.** `src/vc4k/tokenizer.py`, `src/vc4k/dataset.py`, `src/vc4k/model.py`.

---

<a id="iss-02"></a>
## ISS-02 - Greedy decoding collapses to a coarse-grid metronome

**Symptom.** Greedy output repeats one simple pattern, sometimes for a whole song, and barely tracks the audio.

**Evidence.** Direct per-song measurement of `formal.pt` greedy (deterministic, reproduces the server exactly):
100% of notes land on the 16th grid, and per song only `pos=0` (1005234: 428 notes, IOI 556 ms; 1026168: 500 notes,
IOI 333 ms), `{0,24}` (1062298) or mostly `{0,24,36}` (1178017). Fine (16th+) share 0 / 0 / 19 / 0% -> mean
**6.1% vs 19.6% human**; greedy also under-generates badly (428 / 500 / 890 vs 3703 / 1759 / 2356 notes).

**Root cause.** The chart target is multimodal, so per-step argmax under unweighted CE follows the marginal mode. The
position mix is quarter 52% / 8th 28% / 16th 15% / rest ~5%, and the formal run passed **no** `--head-weighting` /
`--state-weighting` (ISS-08).

**Resolution.** Partially mitigated: evaluation and generation sample by default (`--eval-temperature`,
`--temperature`), because an F1 measured on the template is meaningless. The root cause is open and is the subject of
ISS-08.

**Correction to an earlier claim (worth keeping).** A clean 6-song re-eval once reported greedy fine 20.3% and
concluded "greedy is no longer a template, so sampling was never required". The direct per-song numbers above show that
was a song-set average: the collapse is still present on most songs (0% fine on three of four). Treat per-song
distributions, not just corpus means.

---

<a id="iss-03"></a>
## ISS-03 - Encoder silently dropped every per-bar summary for ~8% of charts

**Symptom.** For ~8% of charts the decoder received no BAR summary tokens at all, losing its only long-range anchor.

**Root cause.** The guard `sum(bar counts) <= frames` failed for charts containing a **truncated bar**. The crop
length is `round(end * R) - round(start * R)`, while bar spans were taken as the nominal `R * meter`; the tokenizer
convention "every uninherited timing point starts a bar" makes mid-bar points truncate a bar below its nominal meter, so
the two totals disagreed and the guard dropped *everything*.

**Resolution.** `bar_slot_spans(schedule, first_bar, last_bar)` returns each bar's **real** rounded span (same
boundaries as `crop_mel`, so the spans tile the crop exactly), and `encode()` clips the tail to the frames that exist
instead of bailing out. Commits `12c9d0f`, `d078e0c`.

**Files.** `src/vc4k/dataset.py`, `src/vc4k/model.py`.

---

<a id="iss-04"></a>
## ISS-04 - POS mask used one meter for the whole song

**Symptom.** On a meter change or a truncated bar, a decoded POS row could point past the bar's real end and decode
into the next bar.

**Root cause.** The mask defaulted to `R * meter_of_bar(first)` for every bar.

**Resolution.** Mask by the current bar's real slot span from `bar_slots` (`_max_pos_for_bar`), clamping past the last
known bar. Commit `12c9d0f`.

---

<a id="iss-05"></a>
## ISS-05 - `generate(max_steps=...)` could index past `dec_pos`

**Symptom.** A long song's slot count can exceed the decoder position table size (`max_tokens`), so `dec_pos` would
be indexed out of range.

**Resolution.** Clamp `max_steps` to `self.dec_pos.num_embeddings` inside `generate()`.

---

<a id="iss-06"></a>
## ISS-06 - `compute_class_weights` pinned the wrong index after EOS removal

**Symptom.** Would have pinned index 1 to weight 1 and left BAR (index 0) inverse-frequency weighted.

**Root cause.** The old code pinned index 1 because index 0 was EOS. After the schema change index 0 became BAR and
index 1 became POS0, so the pin was on the wrong token.

**Resolution.** Pin `head_weight[0] = 1.0` (BAR) and weight only the POS values, with the comment updated. Caught by
review before the formal run; test `tests/test_train.py`.

---

<a id="iss-07"></a>
## ISS-07 - Naive EOS removal left the last bar unterminated

**Symptom.** After removing EOS, an overfit model appended notes into the final bar: target `[BAR,POS0,POS24,BAR,POS0]`
decoded as `[...,POS0,POS24]` - the closing row was never emitted, so the last row of the last bar was lost.

**Root cause.** The decoder had no explicit signal that a bar (in particular the final one) was finished once EOS was
gone.

**Resolution.** `crop_tokens` appends a **closing BAR** to every training target, and `generate()` appends one after
the N content bars; the closing BAR is what stops the fixed-length decode. Commits `e1da60b`, `26ae935`.

---

<a id="iss-08"></a>
## ISS-08 - Unweighted cross-entropy collapses both heads to the majority class

**Symptom.** The state head misses most notes and the position head never emits a 16th greedily - the same shape as the
ISS-02 template, now measured directly.

**Evidence.**
- Key state "none" is ~62% of the entries on POS rows; state recall was 0.18-0.22 on the early runs (0.55-0.68 later).
- Coarse positions (<= 8th) are 85-94% of head targets; greedy emitted no 16th+ at all on the under-trained model.
- The information *is* present one-step: teacher-forced position top-5 fine is 0.97-0.99 and mean P(true fine pos)
  0.41-0.78. Only the argmax never leaves the majority.

**Root cause.** Per-token cross-entropy under severe class imbalance, with no class weighting: the formal run passed
no `--head-weighting` / `--state-weighting` (`scripts/hpc/formal.sbatch:18-23`) so both defaults (`none`) applied.

**Resolution. Open, and now partly measured.** Design (see the appendix for the derivation): train with `sqrt`
inverse-frequency weights (`w_y = (pi_max / pi_y)^0.5`, clipped), then correct at inference with logit adjustment;
and factorise the position head as `P(offset in beat) * P(beat | offset)` so the rare subdivisions are not diluted
across 769 classes. The earlier ablation that seemed to rule this out was confounded - see ISS-11.

**First debug result (job 12966289, configs/debug.toml, 900 steps, d160/L3, 319 train examples).** The weighting
does exactly what the theory predicts **one-step**, at the same scale as the schema-test baseline (job 12959517):

| metric (teacher-forced / one-step) | baseline | weighted |
|---|---|---|
| fine (16th+) top-1 position | 0.606 | **0.666** |
| state recall | 0.544 | **0.575** |
| BAR head accuracy | 0.852 | **0.693** |
| overall head accuracy | 0.758 | 0.731 |

but **free-running generation regressed badly**: sampled micro-F1 0.0333 (baseline 0.2142), 5,126 of 17,839
reference events (29%), and 31% of BAR targets predicted as POS ("failed to advance"; baseline 13.6%). Two
causes, both structural rather than mathematical:

1. **BAR was pinned to weight 1 while all 769 POS classes were up-weighted** (POS6 weight 6.08). Since weighted
   training converges to `p_theta proportional to P * w`, the head systematically under-predicts the structural
   token, which is what the 0.85 -> 0.69 BAR accuracy and the 31% advance failures are.
2. **`sqrt` weighting over raw positions spreads mass onto positions the corpus never uses.** The run emitted
   48th / 64th / 96th / 128th rows (165 / 168 / 55 / 40 predicted) against a reference of **0** for each, while
   under-producing quarter (1165 vs 2770) and 16th (267 vs 1440).

**Second attempt: the factored head (implemented).** The pin was *not* the cause - removing it is a no-op,
because BAR is the most frequent head token, so `class_weights` already gives it weight 1.000 (measured on 205
charts / 236,365 head tokens: BAR 26,851 = 11.4%, natural sqrt weight 1.000; POS0 24,542 -> 1.046). The real
asymmetry is one BAR class at weight ~1 against 769 POS classes each up-weighted.

The head is now factored:

- `struct_out`: a 2-way BAR-vs-POS head, **deliberately unweighted** (weighting a structural decision is not a
  class-imbalance problem).
- `pos_out`: the position distribution, used only on POS rows, weighted at the **subdivision** level - every
  position with the same position-within-beat shares one weight (`compute_class_weights`), so the balanced
  objective applies to quarter/8th/16th/24th/32nd/triplet instead of 769 mostly-empty raw positions.
- `VC4KModel.head_log_probs(struct_logits, pos_logits)` recombines them into the joint
  `log p(BAR) = log softmax(struct)[0]`, `log p(POS_p) = log softmax(struct)[1] + log softmax(pos)[p]`, and
  applies inference-time logit adjustment **per factor**. Generation and every diagnose metric keep their
  previous meaning.
- Checkpoints now carry `pos_weight` (768) and `state_weight`; `struct_weight` is None by design.

Smoke test: `structural split: BAR 546 POS 5407`; `pos weights by subdivision: 16th=1.502 24th=10.000
32nd=1.746 48th=10.000 8th=1.069 quarter=1.000 triplet-8th=3.123`. 136 tests pass. Debug job 12966486 runs the
same configs/debug.toml (steps 900, d160/L3) for an apples-to-apples comparison against job 12966289.

### Second debug result (job 12966486) - structural regression mostly recovered, decode still broken

| metric (teacher-forced, 3 charts, 900 steps) | baseline (unweighted, single head) | test #1 (single head, per-position w) | test #2 (factored, subdivision w) |
|---|---|---|---|
| BAR accuracy | 0.852 | 0.693 | **0.814** |
| failed to advance (BAR target -> POS) | 13.6% | 31.0% | **18.0%** |
| POS accuracy | 0.752 | 0.736 | 0.731 |
| state recall | 0.544 | 0.575 | **0.597** |
| fine (16th+) top-1 position | 0.606 | 0.666 | 0.602 |
| oracle-argmax F1 | 0.2576 | 0.2439 | 0.2553 |
| generated head tokens / reference | - | 52% | **39%** |
| rows/bar (reference 12.59) | 8.39 | - | **4.36** |
| fixed-length greedy F1 | 0.4218 | 0.0761 | 0.0712 |
| sampled micro-F1 | 0.2142 | 0.0333 | (same order) |

**What improved.** The unweighted structural head removed most of the BAR damage: accuracy 0.693 -> 0.814 and
failed-to-advance 31% -> 18%, with one-step overall back at baseline (oracle 0.2553 vs 0.2576) and the best state
recall of the three (0.597). The subdivision weighting also stopped the exotic scatter: predicted 48th / 96th /
128th fell from 165 / 55 / 40 to 6 / 33 / 4.

**What did not.** Free-running generation is still far below the baseline: rows/bar 4.36 vs reference 12.59
(baseline 8.39), generated head tokens 39% of reference, greedy F1 0.0712 vs 0.4218. Predicted subdivisions still
skew the wrong way in the wrong places (64th 261 vs ref 3, 32nd 147 vs 332, 24th 57 vs 223, while 16th is 2 vs
1440 and quarter 522 vs 2770).

**Diagnosis of the remaining decode failure (new).** Decoding the BAR-vs-POS role from the **joint** argmax compares
`P(BAR)` against `max_p P(POS_p)`. Because the position factor is spread over 768 classes, whenever the position head
is uncertain - which is exactly what happens once the decoder is fed its own output - `max_p P(POS_p)` shrinks and
BAR wins the joint, so the decoder advances early and under-generates. Teacher-forced, the same model looks fine
(18% failed-to-advance); that gap is the exposure bias. The factorisation is only half-exploited at decode: the role
decision should use the **structural marginal** `P(POS) = sum_p P(POS_p)`, i.e. compare `log softmax(struct)[0]`
against `log softmax(struct)[1] + logsumexp(pos over the legal positions)`, and only then sample a position.

**Confound to clear.** Test #2 differs from the baseline in five ways at once (weighting, aux loss, difficulty
dropout, encoder-only difficulty, audio-span window), so the 0.42 -> 0.07 decode collapse cannot be attributed to
the head. An ablation is required: one objective axis per arm at a fixed 600 steps, all on the factored head.
### Step 1: role-marginal decode (implemented)

The mathematics. With a = log p(s=BAR), b = log p(s=POS), l_p = log p(p) and sum_p exp(l_p) = 1, the factored
joint is P(BAR) = exp(a) and P(POS_p) = exp(b + l_p). The joint argmax emits BAR iff max_p (b + l_p) < a, i.e.

    joint MAP emits POS  <=>  b - a > kappa,    kappa = -max_p l_p = log(1 / max_p p(p))

kappa is a peakedness penalty, and it is log(max_pos) = log 768 ~ 6.6 nats for a uniform position head. So a
spread position factor silently forces BAR and the decoder advances early: a max over a 768-class factor leaks
into a 2-class decision. Marginalising the position out instead gives

    P(POS) = sum_p P(POS_p) = p(s=POS) * sum_{legal p} p(p) = p(s=POS) when every position is legal
    role-marginal emits POS  <=>  b + log q > a,    q = sum_{legal p} p(p)

so the role decision is exactly the structural head, and q = 0 (no legal position) forces BAR and termination.

A correction to the pitch. Sampling the joint is already sampling the role marginal: the POS mass of the joint is
p(s=POS) and its conditional is p(p). So this mode only changes greedy/argmax decoding, confirmed on obj_debug2.pt
where the two modes are statistically identical at T=1.0.

| song | joint greedy | marginal greedy | joint T=1.0 | marginal T=1.0 |
|---|---|---|---|---|
| 1005234 | F1 0.0680, rows/bar 4.31 | F1 0.0706, rows/bar 5.41 | F1 0.0271 | F1 0.0259 |
| 1178017 | F1 0.0380, rows/bar 3.65 | F1 0.0432, rows/bar 3.78 | F1 0.0264 | F1 0.0301 |

What this rules out. At T=1.0, where the two decodes are mathematically the same, rows/bar is still about 4 against
a reference of about 12. The under-generation is therefore not a decode-rule artefact: it is the structural head
becoming under-confident in free-running (rows/bar r implies p(s=POS) = r/(r+1), about 0.81 generated vs 0.93
reference). Keep the marginal decode as a small strictly-correct improvement; the training objective remains the
suspect, which is what the ablation tests.
### Ablation result (four 600-step arms on the factored head)

Each arm changes exactly one objective axis from the control; architecture, data, steps and decode are identical.
All four are job 12966xxx on the debug partition, 319 train / 78 val charts, 3 val charts diagnosed.

| arm | tf acc | BAR | state recall | state prec | fine top-1 | 16th | oracle F1 | greedy F1 | T=1.0 F1 | rows/chart |
|---|---|---|---|---|---|---|---|---|---|---|
| old baseline (single head, 1200 st, joint decode, note-span) | 0.758 | 0.852 | 0.544 | 0.619 | 0.606 | 0.754 | 0.2576 | 0.4218 | 0.2142 | - |
| A control (no weighting/aux/dropout) | 0.727 | 0.769 | 0.592 | 0.593 | 0.486 | 0.633 | 0.3041 | 0.1118 | 0.0904 | 506 |
| B weighting only | 0.730 | 0.745 | 0.745 | 0.569 | 0.583 | 0.682 | 0.2653 | 0.0815 | 0.0401 | 575 |
| C aux only | 0.736 | 0.769 | 0.572 | 0.599 | 0.520 | 0.668 | 0.2871 | 0.1117 | 0.0978 | 556 |
| D dropout only | 0.734 | 0.799 | 0.485 | 0.623 | 0.532 | 0.677 | 0.2616 | 0.1032 | 0.0898 | 497 |
| all three together (900 st, job 12966486) | 0.736 | 0.814 | 0.597 | 0.608 | 0.602 | - | 0.2553 | 0.0712 | 0.0308 | 564 |

Main effects relative to arm A:

- **weighting**: recall +0.153, precision -0.024, fine top-1 +0.097, oracle -0.039, greedy -0.030, T=1.0 -0.050.
  It does what the theory says one-step, then over-corrects (cells/row 1.59 -> 2.08; 16th predicted 19 vs
  reference 1440 while 64th is 226 vs 3), which the F1 penalises.
- **aux density loss**: recall -0.020, precision +0.006, fine top-1 +0.034, oracle -0.017, greedy -0.000,
  T=1.0 +0.007, rows +50. The only arm with no downside: small gains, no over-prediction.
- **difficulty dropout**: recall -0.107, precision +0.030, fine top-1 +0.046, oracle -0.043, greedy -0.009.
  It makes the model conservative (cells/row 1.59 -> 1.24) and does not fix the difficulty sweep, which stays
  non-monotone in density while fine-percent rises with difficulty.

Three conclusions, in order of confidence:

1. **The objective knobs do not fix free-running generation.** Rows/chart is 497-575 in every arm against a
   reference of ~2296 per chart worth of events; the deficit is upstream of all three.
2. **The factored head improves one-step but not the decode.** Its oracle F1 is the best of the older arms
   (0.304 vs the single-head baseline's 0.258), yet rows/bar is 4.40 vs the baseline's 8.39.
3. **The old baseline comparison is confounded on three axes** - single vs factored head, joint vs marginal
   decode, and note-span vs audio-span window. The 0.42 -> 0.11 greedy drop cannot be assigned to any one of
   them from these runs. Isolating them is the next experiment, starting with the window (one flag) and the head
   (a single-head fallback flag).

**Correction and future direction (weighting).** The free-running columns of the table above (oracle, greedy,
T=1.0, rows/chart) were measured through the cached-decoder bug of ISS-22 and are superseded by the corrected
table there. With the fix, sqrt weighting is neutral on the row-onset metric: arm B 0.6446 vs arm A 0.6420 at
T=0, and 0.6431 vs 0.6388 at T=1.0 *after* logit adjustment - while un-adjusted it falls to 0.5182. Its
one-step fine-subdivision top-1 gain (0.486 -> 0.583) is real but does not convert, because the end-to-end
error is dominated by the structural BAR/POS gate, not by the position head's fine classes. Weighting is
therefore **dropped from the next full run** (configs/formal.toml) and reserved as a future improvement
direction: if reintroduced it must be paired with `--logit-adjust` (appendix) and validated at scale on the
onset metric.

---

<a id="iss-09"></a>
## ISS-09 - Decoder could emit illegal keys and non-monotonic rows

**Symptom.** Played charts contained overlapping objects: a tap strictly inside an open hold on the same column, which
osu autoplay misses.

**Evidence.** `1211012_2573485_T1.0` had **37** overlaps and `1089835_2278485_T1.0` had **4**; every one was a tap
inside an open hold.

**Root cause.** Two independent holes:
1. `_pick_next` sampled the four per-key states **independently**, with no state-transition mask, so a key that was
   already holding could still be given a TAP (or a second HOLD_HEAD).
2. POS rows were free to run **backwards** inside a bar (only duplicates were masked), so a hold head could be followed
   by an *earlier* tail; `decode_notes` then closed it into the past and the resulting objects overlapped.

**Resolution.** `_pick_next` now takes `last_pos` and `open_holds` and masks: positions at or before the last row of
the bar; TAP/HOLD_HEAD on a key that is holding; HOLD_BODY/HOLD_TAIL on a key that is not. `decode_notes` also drops a
tap inside an open hold defensively, so no token stream can render an illegal chart. Commit `dd8b534`.

**Verification.** Overlaps 37 -> 0 and 4 -> 0. Critically, **greedy output is byte-identical before and after** the
masks (1219 / 1324 / 901 notes, 0 LN): the masks only remove what the model should never have emitted, and they change
sampled output only because the model's sampled distribution is chaotic - a single masked step cascades.

---

<a id="iss-10"></a>
## ISS-10 - Training and inference spanned different audio

**Symptom.** Generated charts keep full density through the outro, including digital silence, all the way to the end of
the audio file.

**Evidence.** `1211012_2573485_T0` is a flat 4.8 notes/s for 250 s, including 14 s at -99 dB (true digital silence).
Generated charts place 13-120 notes inside digitally-silent seconds; human charts place **0**. Note count tracks audio
energy at r = 0.71 / 0.58 / 0.68 for humans but 0.01 / -0.14 / 0.47 for the model.

**Root cause.** `whole_song_example` ran from `first_bar_of` to `max(by_bar)`, i.e. the last bar **holding a note**,
while `generate.py` runs to the last bar of the **audio**. Trailing bars - usually silence after the chart ends - were
outside the training distribution, and there is no length or rest head.

**Resolution.** `whole_song_example` now extends to the audio end (`schedule.bar_and_beat((len(mel) - 1) / R)`, with
an optional `last_bar` override), so empty bars and the closing BAR are trained. Commit `dd8b534`. Takes effect on
the next training run; the inference side already used the audio span, so no code change was needed there.

**Files.** `src/vc4k/dataset.py`, `tests/test_dataset.py`.

---

<a id="iss-11"></a>
## ISS-11 - Weighted-CE ablation was confounded by the EOS contract (retracted conclusion)

**Symptom.** Round-2 weighting looked catastrophic: micro-F1 0.0044 (state sqrt) and 0.0106 (both sqrt) vs 0.1478
baseline.

**What actually happened.** Weighting *did* fix the one-step collapse (state recall 0.18 -> 0.50, oracle F1 0.15 ->
0.24, fine subdivisions reappeared) but destroyed free-running generation because the weighted models emitted EOS after
3-35% of bars. The decode then trusted EOS for length. The `inv` arm additionally hit a code bug: EOS was not pinned
to weight 1 yet, so inverse-frequency weighting gave the rarest token the maximum weight and the model learned to stop
immediately.

**Resolution.** The EOS/decode contract that produced the failure no longer exists (ISS-01), so the conclusion
"weighting destroys decode" is **retracted**. The original note in the development log said "loss weighting parked";
the honest statement is "parked behind the decode contract". Re-run the weighting ablation on the fixed-length schema.

---

<a id="iss-12"></a>
## ISS-12 - Evaluation visited examples in sorted order

**Symptom.** The formal run's trainer reported micro-F1 **0.4490**, far above every earlier measurement.

**Root cause.** The run passed no `--limit`, so validation examples were visited in **sorted** order. The first 12 val
charts were only **2 songs** (`1002446` x5, `1005234` x7), not 12 diverse charts. The pilot shuffled
(`--limit 5000 --seed 0`), so 0.1087 vs 0.4490 was never apples-to-apples.

**Resolution.** Always pass `--limit 16400 --seed 0` for evaluation and training: it shuffles while keeping every
chart. Clean re-eval on 6 diverse val songs (61-159 bars): optimistic micro-F1 **0.2878** greedy / **0.2291** sampled.

---

<a id="iss-13"></a>
## ISS-13 - "One-step, not the decode" was only half right

**Original claim.** Oracle-argmax F1 0.3125 vs free-running greedy 0.2878 (~8% relative), so the decode loop is not the
bottleneck and per-step accuracy is.

**Correction.** That is true for the aggregate event F1, but **not** for the finest subdivisions: 24th / 32nd / triplet
are present one-step (F1 0.114 / 0.101 / 0.081) and decode to ~0. So the loop *does* destroy the tail of the rhythmic
distribution. The useful reframing: the aggregate is limited by per-step accuracy (target the conditional, ISS-08), and
the tail additionally needs the decode to be constrained rather than free.

---

<a id="iss-14"></a>
## ISS-14 - Legality mask surfaced microscopic holds

**Symptom.** After ISS-09 masked illegal taps inside holds, 62% of `1062298_T1`'s holds were **44 ms** (one grid slot
at that tempo).

**Root cause.** The model wanted to tap inside a hold; with the tap masked it took the next-best state, HOLD_TAIL, on
the very next row, producing a legal but unplayable micro-LN. The model's hold duration is the real problem; the mask
merely converted one illegal object into another.

**Resolution (mitigation).** `decode_notes` demotes a hold shorter than `MIN_HOLD_MS = 50` to a tap at its head
(commit `dd8b534`). That removed the 44 ms cluster: short holds 1574 -> 433, which is in line with the human rate of
holds under 100 ms. The model-side fix (hold-duration supervision / a minimum-length constraint in the state mask) is
open.

---

<a id="iss-15"></a>
## ISS-15 - The model under-uses audio and over-uses the difficulty scalar

**Symptom.** Charts do not follow the music; they read as a difficulty-appropriate pattern that is only loosely
related to the audio.

**Evidence.**
- Per-second note count vs audio-RMS correlation: human **0.71 / 0.58 / 0.68**, model **0.01 / -0.14 / 0.47**
  (sampled), 0.16 / -0.27 / 0.17 (greedy).
- Difficulty 1 -> 8 moves output from **405 -> 3895 notes** on identical audio.
- Replacing the audio with pure digital silence changes 65-80% of notes (real-vs-silence F1 0.35 sampled, 0.22
  greedy), and can drop a chart to 87 notes - so audio *is* used, it is just a weak modifier.

**Root cause (not an implementation bug).** Difficulty is not concatenated with the audio; it is a constant additive
bias added to every audio token and every decoder row (`x = ... + Linear(1 -> d)(difficulty)`). A 1-D scalar that
essentially *is* notes-per-second explains most of the variance in density, while the audio's contribution to the
conditional is high-dimensional, many-to-one across mappers, and therefore low-signal relative to the entropy floor.
Per-token CE is minimised by the difficulty-conditional marginal, which is largely audio-independent. So "ignoring the
audio" is the CE-optimal thing to do here - the objective does not reward onset alignment.

**Resolution. Open, first attempt not yet effective.** Plan: an auxiliary per-bar activity/density loss (predict
`log1p(notes in bar)` from the existing bar summary); difficulty dropout so audio must carry the signal; add the
difficulty bias to the encoder only; and reweight the head (ISS-08). All four shipped (`--aux-weight`,
`--difficulty-dropout`, `--no-difficulty-in-decoder`, `--head-weighting`/`--state-weighting`; configs/debug.toml)
and were exercised by job 12966289. Result on 1005234 (241 s): density-energy correlation **-0.32** (human 0.71,
formal model 0.01), difficulty sweep still non-monotone (1041 / 511 / 514 / 845 events at 1/3/5/7 vs the formal
model's 363 / 1307 / 2430 / 2982), and only 412 notes against the human 3703. `--logit-adjust` helped marginally
(-0.32 -> -0.24; notes in digital silence 12 -> 5).

**Read this with care.** The run is confounded: it under-generated to 29% of reference, which by itself destroys any
density correlation, and it uses the head weighting that regression-tested badly in ISS-08. The auxiliary loss and
difficulty dropout need an isolated ablation (aux on/off, dropout on/off) on top of a decode that is not already
broken, and a longer/larger run. Do not conclude the density loss does not work yet.

**Decoder difficulty-bias A/B (pre-flight, 8 diverse charts, 600 steps, unweighted + aux + dropout).** The
corrected ablation never isolated `difficulty_in_decoder`: every old model used true, every ablation arm used
false. Running the exact next-formal objective with only that flag changed gives onset-F1 **true 0.6431 /
false 0.5721 at T=0**, and **0.6599 / 0.6692 at T=1.0**. The decoder-side difficulty bias wins greedy by
0.071 and is within noise under sampling, so the next run keeps it on (`configs/formal.toml`). Jobs 12967318
(on) and 12967358 (off); the plain no-knob control scored 0.6523 / 0.6417 on the same charts.

---

<a id="iss-16"></a>
## ISS-16 - Shared state embedding hid per-column identity

**Symptom.** The decoder could not distinguish `[tap,none,none,none]` from `[none,none,none,tap]`: summing one shared
per-state embedding over the columns made the two rows identical, hiding exactly the column / jack / stream structure
the model needs.

**Resolution.** `state_proj` concatenates the four per-column embeddings and projects back to `d_model`. State
recall rose sharply (0.215 -> 0.489 -> 0.55 on comparable runs). `tests/test_train.py::test_state_input_preserves_column_identity`.

---

<a id="iss-17"></a>
## ISS-17 - `stem_strides` silently overrides `conv_stride`

**Detail.** In `ConvStem`, when `strides` is set the total stride is their product and the `conv_stride` argument is
ignored. This is intentional (ConvNeXt-style stem) but easy to trip over: `--conv-stride 8 --stem-strides 1,2,2,2`
happens to agree (8), while `--conv-stride 8 --stem-strides 4,2,2` would give 16. `train_stage1.py` recomputes
`args.conv_stride` as the product, so the `max_enc_tokens` guard stays correct. Kept as documentation rather than
removed, to avoid changing checkpoint compatibility.

---

<a id="iss-18"></a>
## ISS-18 - Shell `while read` over a file corrupted sample folder names

**Symptom.** A generation job read the second showcase folder as `8_2224393` and passed an empty `--osu`, failing with
`IsADirectoryError: [Errno 21] Is a directory: '.'`.

**Root cause.** The list was piped through `while read -r F ... done < file` with unquoted expansion; the loop split
fields and mangled names.

**Resolution.** Copy the explicit `for F in name1 name2; do ...` list into the sbatch (job 12964447) and quote every
path. A recurrent source of "the tool is broken" reports that turn out to be the shell.

---

<a id="iss-19"></a>
## ISS-19 - Shared disk 95% full

**Symptom.** Generating log-Mel for all 16,400 charts would not fit on the shared filesystem.

**Resolution.** `--cached-only` (train / evaluate only charts whose mel is already in the cache, writing no new mel)
added to `train_stage1.py` and `diagnose_stage1.py`. The formal run then used 9,608 examples (7,702 train / 1,906
val) from 9,619 cached charts with 6,781 uncached skipped. Commit `3d8979e`. If the corpus is ever expanded, regenerate
the cache deliberately rather than dropping `--cached-only`.

---

<a id="iss-20"></a>
## ISS-20 - `rsync.sh` needs an explicit remote spec

**Detail.** `scripts/hpc/rsync.sh` requires a full `user@host:path` because the target lives in the git-ignored
`.secret` and the wrapper only supplies the ssh key. The repo's venv is `~/vc4k/.venv`, **not**
`~/vc4k/repo/.venv` - sbatch files must `source "$HOME/vc4k/.venv/bin/activate"`.

---

<a id="iss-21"></a>
## ISS-21 - Event-level F1 understates rhythm (row-onset metric added)

**Symptom.** Every model scores 0.11-0.28 on the event metric while producing charts that, played back, get
most of the rhythm right.

**Root cause (of the metric, not the model).** evaluate.py keys an event by (bar, pos, column, kind) against ONE
reference chart. For a many-to-one target that (a) charges every valid alternative chart as false positives,
(b) mixes placement error with rhythm error, and (c) is dominated by the common subdivisions (quarter is ~52% of
events), so a quarter-note metronome already scores ~0.29.

**Resolution.** vc4k.rhythm compares only ROW ONSETS - the global grid slot of each POS row, columns and key kind
ignored - and reports precision (over-prediction), recall (under-generation), F1 and the raw count ratio, at
tolerance 0 and 1 slot. Wired into diagnose_stage1.py (greedy and the temperature sweep) and scripts/onset_compare.py.

**Measured: 8 diverse val charts (one per beatmapset), local CPU inference, each model on its own training window.**

| model | T | event-F1 | onset-F1 | onset-P | onset-R | rows gen/ref |
|---|---|---|---|---|---|---|
| baseline schema_fixed (single head, notes, 1200 st) | 0.0 | 0.2064 | 0.7598 | 0.8637 | 0.6782 | 5158/6569 |
| baseline | 1.0 | 0.2076 | 0.6867 | 0.6806 | 0.6930 | 6688/6569 |
| latest obj_debug2 (factored head, audio, 900 st) | 0.0 | 0.1150 | 0.4827 | 0.6138 | 0.3978 | 4257/6569 |
| latest | 1.0 | 0.0322 | 0.2613 | 0.3806 | 0.1990 | 3434/6569 |
| formal formal.pt (single head, notes, 20000 st) | 0.0 | 0.2786 | 0.7785 | 0.8165 | 0.7438 | 5984/6569 |
| formal | 1.0 | 0.1390 | 0.6388 | 0.5798 | 0.7112 | 8058/6569 |

**Conclusions.**

1. Onset-F1 is **2.7-4.9x** event-F1 for every model: the models get most of the rhythm right and the event
   metric does not show it. The concern that event-F1 misrepresents performance is confirmed.
2. **The ranking does not reverse**: formal (0.7785) > baseline (0.7598) >> latest (0.4827) at T=0. The new
   pipeline really is weaker at rhythm, not merely "different but valid".
3. **Under-generation is real but not universal.** On 8 diverse songs the baseline already under-produces rows
   (recall 0.6782, ratio 0.79), the formal model is near-balanced (0.7438, 0.91) and the latest new-pipeline
   model is severe (0.3978, 0.65). Sampling raises the baseline/formal row ratio (1.02, 1.23) but makes the
   latest worse (0.52).
4. Event-F1 and onset-F1 agree on the ordering, so the earlier ablation conclusions are not invalidated by the
   metric change - but the absolute quality of the rhythm is far better than event-F1 suggested.

**Caveat.** latest vs formal confounds the pipeline change with scale (900 vs 20000 steps, 319 vs 7702 charts).
The clean pipeline pair is baseline vs latest, and it still favours the old pipeline. The obvious follow-up is to
score the ablation arms (A/B/C/D and the window arm) with onset_compare.py - local inference, no submission - so
the head, the window and the objective are separated under the better metric.

**Correction (ISS-22).** The `latest` rows above were measured with a decoder bug: the cached path applied a
`difficulty_in_decoder` bias the model never trained with. Re-decoded correctly, `obj_debug2` scores onset-F1
**0.7225** at T=0 (not 0.4827) on 6 diverse charts, against baseline 0.7457. Conclusion 2 below - "the new
pipeline really is weaker at rhythm" - overstates a decode artefact; the real remaining regression is at
sampling temperature, and it is concentrated in the weighted models. See ISS-22 for the corrected table.

---
<a id="iss-22"></a>
## ISS-22 - Cached decoder ignored the difficulty-in-decoder flag

**Symptom.** After the weighting/aux/dropout objective landed, free-running generation looked far worse than
the one-step metrics: `obj_debug2` (factored head, 900 steps) scored onset-F1 0.4827 while the old single-head
baseline scored 0.7598 (ISS-21), even though its teacher-forced numbers were healthy (BAR 0.814, fine top-1
0.602). The gap looked like a modelling regression in the new pipeline.

**Root cause.** `VC4KModel._generate_cached` builds each decoder step's input tensor by hand instead of calling
`forward()`. When the optional decoder-side difficulty bias was introduced (`difficulty_in_decoder`, 278c1cf,
ISS-15), only `forward()` was guarded; the cached path kept `x = x + self.diff(difficulty)`. `generate()` uses
the cache by default, so **every checkpoint trained with `--no-difficulty-in-decoder`** - the objective
ablation (A/B/C/D), the window arm and both `obj_debug` runs - was decoded with a conditioning term it never
saw. The flag-on models (schema_fixed, formal) were untouched, so the damage looked like it came from the new
pipeline, and the ablation compared corrupted new models against an uncorrupted old one.

**Evidence.** 3 diverse val charts, local CPU, cached (`use_cache=True`, the default) vs uncached:

| model | T | decode | onset-F1 | onset-P | onset-R | rows gen/ref |
|---|---|---|---|---|---|---|
| obj_debug2 (did=False) | 0.0 | cached (bug) | 0.4782 | 0.6114 | 0.3926 | 1899/2957 |
| obj_debug2 | 0.0 | uncached | **0.7130** | 0.6986 | 0.7281 | 3082/2957 |
| obj_debug2 | 1.0 | cached (bug) | 0.2600 | 0.3856 | 0.1961 | 1504/2957 |
| obj_debug2 | 1.0 | uncached | **0.4953** | 0.5512 | 0.4498 | 2413/2957 |
| baseline (did=True) | 0.0 | cached | 0.7811 | 0.8272 | 0.7399 | 2645/2957 |
| baseline | 0.0 | uncached | 0.7811 | 0.8272 | 0.7399 | 2645/2957 |

The stray bias added an "advance to the next bar" pressure, so the buggy decode emitted ~40% fewer rows than
the reference: the apparent under-generation was largely this. The baseline is bit-identical either way,
which confirms the cache path is otherwise exact.

**Fix.** Guard the cached input with `self.difficulty_in_decoder` (968c6f8) and add
`test_cached_generate_respects_an_encoder_only_difficulty`. 145 tests pass.

**Corrected objective ablation.** 8 diverse val charts, one per beatmapset (reference 6569 rows), local CPU,
fixed code. onset-F1 at T=0, T=1.0, and T=1.0 with `--logit-adjust` (local run, job bash-325, 2026-10-11; numbers also in data/hpc/STATUS.md):

| model | head | steps | knobs | window | T=0 | T=1.0 | T=1.0 + logit-adjust |
|---|---|---|---|---|---|---|---|
| formal | single | 20000 | - | notes | 0.7785 | 0.6388 | - |
| baseline schema_fixed | single | 1200 | - | notes | 0.7598 | 0.6867 | - |
| obj_debug2 | factored | 900 | w+aux+dd | audio | 0.7109 | 0.4661 | **0.6543** |
| obj_debug | single | 900 | w+aux+dd | audio | 0.6916 | 0.4301 | - |
| B_weight | factored | 600 | weight | audio | 0.6554 | 0.4968 | **0.6816** |
| A_control | factored | 600 | - | audio | 0.6523 | 0.6417 | 0.6417 |
| C_aux | factored | 600 | aux | audio | 0.6394 | 0.6741 | - |
| W_notes | factored | 600 | - | notes | 0.6316 | 0.6882 | - |
| D_dropout | factored | 600 | dropout | audio | 0.5724 | 0.6978 | - |

(`A_control` carries no weights, so adjustment is a no-op - it is the control for the adjusted rows. `obj_debug`
is single-head with a 769-way `head_weight`; the per-factor adjustment has no weights for it.)

**Conclusions.**

1. **The "collapse" was the bug.** With the fix, baseline 0.7598 vs obj_debug2 0.7109 at T=0 - a gap of 0.049,
   not 0.28. At T=1.0 adjusted it is 0.6867 vs 0.6543. The new pipeline is close to the old one, and the ISS-21
   conclusion that it "really is weaker at rhythm" was mostly an artefact.
2. **The remaining regression is sampling, not greedy, and it is the un-corrected weighting.** Every unweighted
   arm holds 0.64-0.70 at T=1.0, while the weighted runs fall to 0.43-0.50. Subtracting `log w` before the
   softmax (`--logit-adjust`) restores B_weight 0.4968 -> 0.6816 and obj_debug2 0.4661 -> 0.6543. Greedy is
   nearly unaffected; the temperature sweep exposes the miscalibration. The appendix predicted it.
3. **The buggy arm conclusions do not survive.** Under the fixed + adjusted measurement, dropout is the best
   T=1.0 arm (0.6978), then note-span (0.6882 vs audio 0.6417) and aux (0.6741), while under greedy the ordering
   is audio-before-notes and dropout last. The earlier "drop difficulty dropout" call was a decode artefact.
4. **Under-generation is an arm property, not a universal failure.** At T=0 the unweighted arms emit
   3238-4025 rows against 6569 (ratio 0.49-0.61), the baseline 5158 (0.79), while `obj_debug` over-generates
   (10516, 1.60). Adjusted sampling brings the weighted models to ~5000 rows (0.75-0.77): row count and recall
   move together.
5. **Event-F1 remains unusable for selection.** The sparse under-generating arms score *higher* event-F1
   (A_control 0.3818) than the much better baseline (0.2064), another instance of ISS-21.

**Structural fix.** The two decode paths now share `_decoder_input`, which is the only place the decoder input
terms are added, so the cached path cannot drift from `forward()` again. The bug survived because
`_generate_cached` had duplicated that construction and the cached-vs-uncached regression test only covered the
default (`did=True`) model, which is why 145 tests passed throughout.

<a id="iss-23"></a>
## ISS-23 - Audio onset alignment is not rewarded by the objective (designed, postponed)

**Motivation (ISS-15).** The model's note density barely tracks the audio: per-second note count vs audio-RMS
correlation is 0.01 / -0.14 / 0.47 for the model against 0.71 / 0.58 / 0.68 for humans, and replacing the
audio with digital silence changes 65-80% of the notes. Per-token CE is minimised by the difficulty-
conditional marginal, which is largely audio-independent, so nothing in the current loss
(`struct CE + pos CE + state CE + aux density`) rewards *where in the audio* a row lands - the aux term only
asks the encoder to predict notes-per-bar.

**Proposed auxiliary.** Add an onset-alignment term that ties the decoder's row output to the audio's local
onset/energy structure, e.g. a per-slot onset head on the encoder (predicting a locally normalised
onset-strength envelope) whose loss is a correlation/BCE term clipped so it cannot dominate the token loss;
or an alignment term between the per-bar POS-row mass and the bar's onset energy. This is the finer-grained
successor to the bar-density aux, which only produced small gains (ISS-08 / ISS-22 tables).

**Caveat - the obvious target is noisy.** The offline probe `data/vc4k/probe/onset_align.py` (librosa onset
envelope) found *lower* mean onset strength at human notes than at uniformly random times (ratio 0.75-0.83,
13.7-14.9% of notes above the random mean) on three charts. The uniform-time control is biased toward loud
sections, but the result also shows a naive envelope does not separate human rows from chance, so any
auxiliary must normalise locally (per-bar or per-phrase) and be validated on the row-onset metric, not on the
auxiliary loss itself.

**Status.** Designed, not implemented; deliberately **postponed to after the next formal run** so that run's
objective stays the validated one. If it lands it becomes its own ablation arm (an aux-weight sweep) scored
with `scripts/onset_compare.py`.

<a id="iss-24"></a>
## ISS-24 - More data and steps did not lift the row-onset metric

**What ran.** `formal2` = fresh factored head, unweighted, aux 0.2, difficulty dropout 0.3,
difficulty_in_decoder=true, audio span, **13,100 train / 3,277 val charts** (16,377 examples), 20,000 steps.
The previous best `formal` = single head, no aux/dropout, note span, 9,608 usable charts, 20,000 steps.
Training was healthy (val loss 15.36 -> 1.06; mel cache 16,400/16,400; job 12967471 completed).

**Evidence - 14 diverse val charts, onset-F1 (same reference set, 14,908 rows):**

| model | T=0 | T=1.0 | rows T=0 / T=1.0 |
|---|---|---|---|
| baseline schema_fixed | 0.7381 | 0.6789 | 10966 / 15170 |
| formal (old single-head) | 0.7419 | 0.6423 | 11922 / 16827 |
| formal2 (new) | 0.6539 | 0.5447 | 10290 / 22633 |

**Reading.** The enlarged, longer run is ~0.09 worse at T=0 and ~0.10 worse at T=1.0 (where it
over-generates 1.52x). It is essentially the 600-step factored control A (0.6431 / 0.6599 on 8 charts):
roughly 40x the data and 33x the steps did not move the matched metric. The in-run 4-chart diagnostic
looked better (greedy onset 0.7134, row ratio 0.96), but those charts are much denser (~1,492 reference
rows/chart vs ~1,065 on the 14-chart sample) - a sample artefact, not a win.

**Cause (hypothesis, not isolated).** The objective/architecture changes (factored head, aux density,
difficulty dropout) are net-negative at greedy; data and steps are not the bottleneck. Dropout is the known
greedy-cost arm (ISS-22 corrected table), and formal2 under-generates at T=0 (row ratio 0.69).

**Caveats.** `schema_fixed` trained with `limit=400` while this eval uses the 16,400-chart val split, so its
row may be optimistic from overlap; `formal` and `formal2` are clean (`limit=null` / `16400`). The
formal-vs-formal2 pair still confounds head, objective and window.

**Next.** A single-head, no-aux/dropout run on the same enlarged data - fresh, or resumed from `formal.pt`
via `--init-from` / `--resume` - to separate "more data" from "objective change". Do not add more data or
steps on the current objective until that is answered.

<a id="iss-25"></a>
## ISS-25 - Generated row placement is essentially uncorrelated with the music

**Symptom (user, playing the four review charts).** The charts are playable and now place fine rows, but
they are "irrelevant to the music", and dense rows still appear over the silent ending.

**Evidence.** Four held-out songs: rows-per-bar vs per-bar audio RMS (Pearson), and mean librosa onset
strength at generated rows divided by the mean at uniform-random slots in the same song:

| song | human corr(rows, RMS) | formal2 corr | formal corr | formal2 onset/random |
|---|---|---|---|---|
| Realize | +0.53 | -0.32 | +0.12 | 0.96 |
| Sthenno | +0.53 | -0.07 | +0.18 | 0.92 |
| Oracion | +0.34 | +0.13 | -0.07 | 0.83 |
| BLACK or WHITE? | +0.40 | -0.03 | +0.18 | 0.81 |

- Human charts track the audio (+0.34..+0.53); both models are ~0 or negative.
- Onset strength at generated rows is 0.81-0.96x random - generated rows are not preferentially on
  musical onsets at all.
- Per-bar corr(generated, human reference) is -0.25..+0.26: the row density does not follow the
  reference either.
- Tail/silence: on Sthenno formal2 emits 177 rows after the last reference note and 116 rows in bars whose
  RMS is below 5% of the song median (reference 0); BLACK or WHITE? emits 155 / 97. That is the
  dense-ending symptom.

**Audio-swap test (Sthenno, formal2, T=1.0, same seed).** Real mel vs all-zero mel vs bar-shuffled mel:
corr(real output, silence output) = 0.00 and corr(real, shuffle) = 0.15, so the audio does change the
output substantially - but none of the three patterns correlates with the real energy (real +0.05,
silence -0.08, shuffle +0.19). The model reacts to the audio globally without tracking local
energy/onsets.

**Not a front-end bug.** `log_mel_for_song` emits exactly one frame per 1/48 beat (`n_slots = ceil(beat*R)`),
so mel frames, `bar_slots` and tokenizer positions are 1:1, and the bar-summary pooling uses the same
`bar_slots`. The failure is in what the objective makes the decoder do (ISS-15): teacher-forced per-token CE
is minimised by the difficulty-conditioned marginal, and the audio is only a weak perturbation. Difficulty
conditioning is weak as a control too: target 5.0 produced in-game star ratings of 4.01 (Oracion), 7.66
(Sthenno), 9.35 (Realize) and 9.64 (BLACK or WHITE?).

**Next.** The onset-alignment auxiliary (ISS-23) is now the top candidate; alternatives are stronger
difficulty dropout (ISS-15) and decoder prefix dropout so placement must come from memory. Score with the
per-bar energy correlation and the onset/random ratio, not onset-F1 alone - a generic dense grid already
scores ~0.7 onset-F1.

<a id="iss-26"></a>
## ISS-26 - Framework review: no plumbing bug, but the audio path is too coarse and unanchored

Note: The "coarse audio" issue may not be the primary cause, because the convolutions in the audio path may preserve the detailed timing information. Waiting for `formal3` results to confirm.

**Question.** Is the model simply undertrained, or is the framework wrong?

**Answer: not undertrained, and the plumbing is correct.**

- Training fits the objective (val loss 15.36 -> 1.06) and the overfit-one-chart gate drives an 8-bar crop
  from loss 9.93 to **0.0001** in 300 steps, so the model can represent the target.
- Measured input rates: audio 44,100 Hz, FFT 512 (~11.6 ms window); mel exactly **48.002 frames/beat**
  (one per 1/48 beat), conv stem (strides 1,2,2,2; total 8) gives **6.001 tokens/beat**.
- Checked and correct: mel frames <-> bar_slots <-> tokenizer positions are 1:1; `bar_slots` tile the crop;
  head target is `heads[1:]` with input `heads[:-1]`; bar summaries pool the same `bar_slots`; encoder and
  decoder masks match their dense reference; cross-attention is unmasked; cached == uncached generation.
- Scaling 40x data and 33x steps did not move the metric (ISS-24), which also argues against undertraining.

**Latent bug (real, rare).** `encode` builds `counts = [slots // conv_stride for slots in bar_slots if
slots // conv_stride > 0]` and pools one summary per kept bar. A bar shorter than the stem stride (8 slots,
1/6 beat, i.e. pathological timing) is dropped instead of contributing a zero summary, so every later
summary is associated with the wrong bar. Harmless for normal bars (>= 1 beat = 6 stem tokens) but it should
keep a zero summary rather than drop the index.

**Structural gap 1 - the encoder is 8x coarser than the output grid.** The decoder places rows on the
1/48-beat grid (16th = 12 slots, 24th = 8, 32nd = 6, 48th = 4) but the audio tokens it can attend to are
8 slots apart. It can represent 24th-note timing (exactly one token) but not 16th (1.5 tokens), 32nd (0.75)
or 48th (0.5); fine onsets cannot be localised from the memory. Reducing the stem total stride to 2-4, or
exposing a finer audio feature to the decoder, is required for real onset alignment.

**Structural gap 2 - the decoder has no absolute musical position.** Its input is the previous head (BAR or
bar-relative POS(p)), the four key states, the key-state embedding, the row-step index `dec_pos`, and the
difficulty. It never receives the absolute bar/beat, and all BAR inputs share one embedding, so cross-
attention has to learn to match content to memory without a time anchor. Adding an absolute beat (or bar
index) embedding to the decoder input, or a relative-position bias on cross-attention, is the cheapest way
to let it attend to the right part of the song.

**Objective.** Even with those fixed, teacher-forced per-token CE admits the audio-independent difficulty-
conditioned marginal (ISS-15/ISS-25); the onset-alignment auxiliary (ISS-23) is still needed.

**Next (in order).** (1) fix the summary-drop alignment bug; (2) add an absolute-position decoder embedding;
(3) reduce the encoder stride so onsets are resolvable; (4) add the onset-alignment auxiliary. A debug arm
should measure per-bar energy correlation and onset/random, not onset-F1 alone.

<a id="iss-27"></a>
## ISS-27 - Cross-attention is near-uniform and unaligned with the music

Note: Important issue after `formal2` experiment.

**Question (user).** The model may want to use the music but cannot localise where the chart currently is.

**Method.** Teacher-force one whole song (Sthenno, 2,049 heads) through `formal2` and capture every decoder
layer's cross-attention with a `need_weights=True` patch. Memory is 3,600 audio tokens (6/beat) plus 150 bar
summaries. Per POS target row: normalised attention entropy (1.0 = uniform), the softly-attended audio slot
(probability-weighted token index x stride) versus the row's true slot, the attention mass within +/-1 audio
token of the true token (chance 3/3600 = 0.001), and corr(attended, true) over the song.

| layer | norm. entropy | abs(attended - true) | mass near true token | corr(attended, true) |
|---|---|---|---|---|
| 0 | 0.905 | 135.7 beats | 0.001 | +0.10 |
| 1 | 0.871 | 136.2 beats | 0.001 | +0.03 |
| 2 | 0.859 | 131.8 beats | 0.001 | +0.18 |
| 3 | 0.883 | 134.8 beats | 0.001 | +0.10 |
| pooled | 0.879 | 134.6 beats | 0.001 | +0.10 |

**Reading.** Cross-attention is almost uniform over the whole song (0.88 of uniform entropy), the attended
position is ~135 beats from the row's true position on a ~600-beat song, the mass on the correct audio token
is exactly chance, and there is no monotone tracking (corr +0.10). The decoder is not subtly misaligned; it is
effectively **not looking at the audio at all**. This confirms the user's hypothesis and ISS-26 Gap 2: the
decoder has no absolute musical position, and plain CE never forces the query to match memory position.

**Plan (recorded before implementation).** (1) absolute beat / bar-index embedding on the decoder query;
(2) supervised cross-attention alignment from the exact (bar,pos) -> audio-slot map already built in
`dataset.py`, as a KL/CE term on the cross-attention weights; (3) optional monotonicity/coverage regulariser;
(4) finer encoder stride so fine onsets are resolvable (ISS-26 Gap 1). Acceptance: per-bar energy correlation
and onset/random ratio, plus this probe again (entropy down, near-token mass up, corr up).

**Baseline.** Tagged `v0.2-formal2-baseline` before these changes.

**Implementation (plans 1-2).** Both mechanisms are in and off by default, so every pre-ISS-27
checkpoint still loads (`time_embed` is inferred from `dec_bar_pos.weight`, as `head_mode` is from
`head_out.weight`):

1. **Absolute decoder position** (`VC4KModel._infer_time`, `time_embed=True`). Two tables — bar index
   (`dec_bar_pos`, indexed within the crop) and in-bar subdivision (`dec_inbar_pos`, with `max_pos`
   reserved for a BAR row) — are added to every decoder query. `forward` infers them by counting BARs
   in the prefix; the KV-cache loop carries them forward, because it sees one row at a time. `dec_pos`
   (the output-row ordinal) is kept as well.
2. **Supervised cross-attention alignment** (`time_embed`-independent; `--align-weight`).
   `BandedDecoderLayer(refresh return_attn=True)` returns each layer's head-averaged cross-attention;
   `train.alignment_index` maps each output row's target token to its true audio token using the same
   per-bar mean-pool boundaries as `encode`; `train.attention_alignment_loss` is the cross-entropy
   between that attention over the audio tokens and a normalised Gaussian target (sigma in audio
   tokens, default 1.5), with no mass on the summaries so they stop absorbing attention. The loss is
   folded into `batch_loss` as `align_weight * loss`.

**Local smoke (CPU, 8-bar crop, d64/1 layer, `time_embed` + `align_weight=1.0`, 150 steps).**

| | norm. entropy | abs(attended - true) | mass near true token |
|---|---|---|---|
| before | 0.981 | 7.81 beats | 0.015 (chance 0.016) |
| after | 0.365 | 0.04 beats | 0.671 |

So the objective does reach the attention: one layer sharpens from uniform to a 0.04-beat error and
0.67 near-token mass. Training stayed stable (total 21.8 -> 1.9, head 12.8 -> 0.011). 153 unit tests
pass, including cached-vs-uncached decode equality with `time_embed` and gradient flow into the
attention and the new embeddings. The refactored `scripts/probe_attention.py` (now using the model's
own `return_attn`) reproduced the baseline numbers above exactly (0.879 / 134.61 / 0.001 / +0.10).

**Debug run (job 12975979, completed).** `configs/debug_align.toml`: the intended full-run objective
(factored, unweighted, aux 0.2, dd 0.3, did=true) plus `time_embed=true` and `align_weight=1.0`, at
debug scale (319 train / 78 val charts, d160/3L, 600 steps). Loss 20.48 -> 5.44 (head 9.17 -> 1.04,
state 3.04 -> 0.77; val 13.36 -> 1.98); T=1.0 onset-F1 0.5868. The same Sthenno probe, on the same
checkpoint the full run will use:

| | norm. entropy | abs(attended - true) | mass near true token | corr(attended, true) |
|---|---|---|---|---|
| baseline `formal2` | 0.879 | 134.6 beats | 0.001 (chance) | +0.10 |
| `debug_align` (600 steps) | 0.595 | 33.4 beats | 0.141 | +0.96 |

Per layer: entropy 0.654 / 0.572 / 0.558; distance 47.8 / 27.5 / 24.9 beats; near-mass 0.111 /
0.155 / 0.159; corr +0.93 / +0.97 / +0.98. The decoder now tracks the music instead of reading it as
a bag: correlation goes from noise to +0.96 and near-token mass from chance to 0.14. Attention is
still broad (>1 token).

**Weight sweep (jobs 12976222-12976226, all completed).** Five 600-step arms differing only in the
loss weights. `scripts/probe_attention.py --generate` first decodes the song free-running, then
teacher-forces the *generated* prefix: because decoding is causal, that reproduces exactly the
attention the free-running decode used at each step, so the generated column is a free-running
measurement (self-consistency between the emitted position and where the model looked). Pooled over
layers; near-mass chance = 0.001.

| arm | `time_embed` | `align_weight` | `aux_weight` | teacher corr | teacher near | generated T=1.0 corr | generated T=1.0 near | head loss |
|---|---|---|---|---|---|---|---|---|
| `formal2` (baseline) | no | - | 0.2 | +0.10 | 0.001 | - | - | - |
| `teonly` | yes | 0.0 | 0.2 | +0.04 | 0.001 | +0.02 | 0.001 | 1.02 |
| `aonly` | no | 1.0 | 0.2 | +0.82 | 0.005 | +0.80 | 0.005 | 1.07 |
| `align03` | yes | 0.3 | 0.2 | +0.61 | 0.013 | +0.58 | 0.015 | 1.03 |
| `debug_align` | yes | 1.0 | 0.2 | +0.96 | 0.141 | +0.95 | 0.125 | 1.04 |
| `aux50` | yes | 1.0 | 0.5 | +0.96 | 0.149 | +0.95 | 0.144 | 1.06 |

Conclusions:

1. **The position embedding alone does nothing** (`teonly` +0.04): CE never forces the query to use
   its coordinate. The alignment loss is what makes cross-attention read the audio.
2. **The alignment loss alone tracks** but is diffuse (`aonly` +0.82, near-mass 0.005 = 6x chance):
   without the coordinate the query can follow the music coarsely but cannot sharpen.
3. **Position + `align_weight=1.0` is sharp** (near-mass 0.14-0.15 = 170x chance, corr +0.96).
4. **`align_weight=0.3` is too weak** (+0.61, near 0.013); keep 1.0.
5. **`aux_weight` 0.2 vs 0.5 is indistinguishable** (same corr and head loss, near-mass within
   noise), so the aux weight is not a useful lever here.
6. **Free-running equals teacher-forced for every arm** (e.g. +0.96 -> +0.95): the alignment is not a
   teacher-forcing artifact, and the probe's replay shortcut is validated.
7. **onset-F1 does not see any of this.** Across arms it spans 0.585-0.611 (teonly, the unaligned
   control, is highest), consistent with ISS-21/ISS-25: the onset metric is insensitive to whether the
   model uses the audio. Selection must use per-bar energy correlation + onset/random and listening,
   not onset-F1.

**Full run (job 12976884, completed).** `configs/formal3.toml` = the sweep winner at full scale:
`time_embed=true`, `align_weight=1.0`, `aux_weight=0.5`, factored/unweighted/did=true, 15,000 steps
(8h51m), val loss 16.31 -> **1.032** (head 0.34 / state 0.61). The attention probe on `formal3`
(Sthenno, same song) sharpened far beyond the debug arm:

| probe | entropy | abs(att - true) | signed | near mass | corr |
|---|---|---|---|---|---|
| `debug_align` (600 steps) | 0.595 | 33.4 beats | - | 0.141 | +0.96 |
| `formal3` teacher-forced | 0.236 | 0.23 beats | -0.07 | **0.637** | +1.00 |
| `formal3` generated T=1.0 | 0.234 | 0.27 beats | +0.22 | 0.639 | +1.00 |
| `formal3` generated T=0 | 0.263 | 0.89 beats | -0.51 | 0.575 | +1.00 |

The signed offset is small (-0.07 to +0.22 beats) and future/past mass is balanced (0.19/0.17), so the
non-causal encoder is not driving a lookahead bias: the query sits on the row's own audio.

**Acceptance (8 charts, T=1.0).** The new `scripts/audio_alignment_report.py`:

| | corr(rows/bar, bar energy) | quiet-bar rows |
|---|---|---|
| human reference | **+0.55** | 4.9% |
| `formal2` baseline | +0.08 | 9.3% |
| `formal3` | **+0.48** | **5.1%** |

All eight charts improved (largest: -0.05 -> +0.61 and -0.01 -> +0.69). This is the decisive
acceptance result: at 600 steps the same metric was flat (+0.17 -> +0.18), and only at 15k steps did
the alignment fix translate into chart-level tracking. The quiet-bar row rate is now at the human
level. The residual onset-ratio metric stays uninterpretable in absolute terms (human 0.66).

Still short of human: greedy T=0 under-produces fine subdivisions (16th 33 vs 2952 reference), and the
model over-generates on dense songs (Sthenno T=1.0 4155 notes). Difficulty control remains weak.

**Not yet done.** (3) monotonicity/coverage regulariser; (4) finer encoder stride to resolve fine
onsets (ISS-26 Gap 1). The acceptance metrics for the debug/formal runs remain per-bar energy
correlation and onset-at-rows/random ratio, plus this probe.

---
## Appendix - Class weighting and logit adjustment

Notation: `P(y|x)` is the true conditional, `p_theta(y|x)` the model, `w_y > 0` per-class weights, `pi_y` the class
marginal.

**Unweighted CE** minimises `R = E_x[-sum_y P(y|x) log p_theta(y|x)]`, whose unique minimiser is `p_theta = P`.

**Weighted CE** minimises `R_w = E_x[-sum_y P(y|x) w_y log p_theta(y|x)]`. For fixed `x`, minimising over the simplex
with a Lagrange multiplier `lambda`:

```
d/dp_y [ -sum P(y|x) w_y log p_y + lambda( sum p_y - 1 ) ] = 0
  =>  p_y  proportional to  P(y|x) w_y
  =>  p_theta*(y|x) = P(y|x) w_y / Z(x),     Z(x) = sum_y P(y|x) w_y
```

Consequences:

1. **Weighting reweights the target; it adds no information.** The argmax under weighted CE is `argmax_y P(y|x) w_y`
   -- a prior-shifted decision rule. With inverse-frequency weights `w_y proportional to 1 / pi_y` it becomes the
   "balanced" posterior `proportional to P(y|x) / pi_y`, i.e. the Bayes rule for a uniform class prior.
2. **It encodes a different cost.** Unweighted CE's argmax minimises expected 0-1 loss under the data prior; weighted
   CE's argmax minimises 0-1 loss where a miss on class `y` costs `proportional to 1 / w_y`. Since a chart is judged
   on playability, per-token 0-1 under the data prior is the wrong cost.
3. **Inference-time correction (logit adjustment).** Since `log p_theta = log P + log w_y - log Z(x)`,
   ```
   P(y|x) = softmax( z_y - log w_y )          z = network logits
          = ( p_theta(y|x) / w_y ) / sum_y ( p_theta(y|x) / w_y )
   ```
   so dividing the probability by `w_y` and renormalising (equivalently, subtracting `log w` before the softmax)
   recovers the data distribution exactly; `Z(x)` cancels. This is why a weighted-trained model does **not** have to
   over-generate rare classes at sampling time.
   Caveat: the *restored* argmax is `argmax P` (the ordinary mode), while the *balanced* argmax is `argmax P w`. Use
   raw logits for low-temperature/argmax output and `softmax(z - log w)` for unbiased sampling.
4. **Variance.** The gradient is `-w_y grad log p_theta(y|x)`, so rare classes take larger steps. `sqrt` weighting
   plus a clip (`--max-weight`) is the variance-reduced compromise; `inv` weighting is the most aggressive and is
   what collapsed earlier (see ISS-11).
5. **Relation to focal loss.** Focal `(1-p)^gamma` focuses on *hard* examples; class weighting focuses on *rare*
   classes. They address different halves of the imbalance and can be combined.

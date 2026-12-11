# Plan: clean v3 + plan head (archived)

> **Archived.** This was the v4a plan-head plan. It did not produce a production model; the
> current plan is [../PLAN.md](../PLAN.md). Kept for the experiment record.

> **Current (2026-10-30).** The plan-conditioning line is deprecated for now. The candidate is
> `v4a20_census150.pt` (900-step plan-free fine-tune): 15-song/3-seed star +0.32/0.78, slope
> 1.19, `ident_run` max 20.7, hold 0.062. The remaining target is music-aligned repetition, not
> plan authority. The next run is a 600-step fine-tune on a 400-song pool with contrast restricted
> to before/entry/inside cuts and sampled uniformly; see [ISS-V4-10](ISSUE-V4.md#iss-v4-10).
> The sections below describe the earlier plan-head line and are kept as history.

Status: v4a and v4a.1 *did* train the decoder jointly, but their plan paths were either
zero-initialised dead (v4a) or too weak and one-sided (v4a.1). v4a.4 was head-only by design and is
the current head artifact; v4a.5's run is invalid; v4a.6 was abandoned. None of these is a clean
joint training with a working plan path. The next step is that clean experiment, not a new
mechanism. Version status: [VERSIONS.md](../VERSIONS.md); failure details: [ISSUE-V4.md](ISSUE-V4.md).

## 1. Current model

- Backbone: v3 (`v3.pt`), 13,688,692 parameters, `V2Model`: d_model 256, 6+6 layers, nhead 4,
  RoPE, banded self-attention (band 16), banded cross-attention (`cross_band=128`), joint 5^4
  state head, whole-song decode.
- Plan head: 8-bar windows, three channels (rows/bar, events/row, hold fraction). Events =
  tap + hold-head + hold-tail; `HOLD_BODY` is excluded.
- `v4a4_planlevel_events.pt` is v3 + a head-only-trained plan head. The **head** is current; it
  is not a coupled model, because the decoder was frozen while the head was trained.

## 2. What is settled

- The plan is per 8-bar window; the second channel is events/row.
- The head is learnable: rows/bar error ~8.9%, events/row ~9.6%, window r .83/.74 on frozen v3
  features.
- Training-side only: no controller, no inference-time count adjustment, no style conditioning.

## 3. Next step: train v3 + plan head together

v4a and v4a.1 trained the decoder jointly, but the plan path was dead or too weak; v4a.4 was
head-only. The clean experiment is a joint training with a path that is live from step 0:

1. Start from `v3.pt`. Train the plan head and the decoder **together** (no frozen stage, no
   head-only run). The v4a.4 head weights can initialise the head; they are not a coupled model.
2. Give the decoder one simple conditioning path. Two candidates, to be compared in a short
   controlled run rather than decided in advance:
   - a per-window plan embedding added to the decoder input, with a trainable projection (not
     zero-initialised);
   - a logit bias with a learnable scale, trained from step 0.
3. Loss: the existing CE (struct/pos/joint-state) plus the plan window Huber; optionally the
   chart-level loss. No centring, no blend, no budget feature.
4. Train on the whole-song examples, 300-1000 charts, short runs first. Hold out the 30-song set.
5. Measure two things before anything else:
   - **causality** - does changing the plan change the output? Compare predicted, zero, rolled,
     and oracle; `rolled` must differ from `predicted`.
   - **level** - do the produced rows/bar and events/row track the plan and the human profile on
     the 30-song set?

If the joint training still ignores the plan, the next question is *why* (teacher-forced prefix
reveals the level, plan path has no gradient, capacity), not a new mechanism.

**Debug evidence (2026-10-26).** A 40-step self-prefix fine-tune of v4a.4 on six songs made the plan
path causal and fixed the base bias's pathological holds, but did not solve the level. Adding
`plan_match_loss` alone did not fix it in four 40-step arms either. The corrected 300-step,
20-song run (8 held-out; encoder/head lr 1e-5, decoder 1e-4) kept the head calibrated (rows 11.5%,
events 12.6%) and improved on v3: star signed -0.57 / abs 0.68 vs +0.72 / 0.80, `ident_run` 3.25 vs
human 3.38, one-hand 3.78 vs 7.53. But it **under-generates**: rows/bar 8.43 vs 10.04, notes 1722 vs
2056; plan gain .832, slope .384. This is directional, not a gate pass. The oracle-plan diagnostic
then showed the decoder cannot realise even the human plan: 2170099 stays at 3.46 rows/bar and
434405 at 7.80, while 1677199 fixes rows but not cells. The remaining gap is the decoder row/cell
conditioning and sampling path.

The plan embedding was then implemented (`plan_proj`, logit bias removed) and given a 300-step
short run (`13338837`): star abs 0.62 vs 0.68 for the logit run, 434405 rows 8.08, but 2170099
stayed 3.37 in predicted/zero/oracle and 1677199 cells stayed 1.77 vs 2.38. The teacher-forced count
probe then located the failure: E[rows] ratio 1.002 (2170099 1.039); generated notes were 0.848 of
human (the older 0.746 divided by `gold_cells`, which includes hold tails). The model was locally
calibrated and drifted on its own prefix (exposure bias).

The 3000-step iterative DAgger run (`13339369`, prefixes from the current v4a8 policy) largely
fixed it: star signed/abs **+0.08/0.53** vs v3 +0.72/0.80; 2170099 **1.95 vs 2.14** (243 notes
vs 91); rows 9.70, cells 1.58. Training loss 0.0018 on 20 songs, so the run is now data-limited:
1677199 remains 4.02 vs 5.62 (teacher-forced cell ratio 0.851), holds are 0.078 vs 0.184, and the
head's event channel drifted (13.1% mean; 2170099 -33%). Numbers:
[EVALUATION.md](EVALUATION.md); issue: [ISS-V4-07](ISSUE-V4.md).

The formal 8k run (`13342212`, full 16,290-chart teacher half plus 1k current-policy prefixes) is
the headline estimate. On 30 songs it improves v3 from star +0.74/0.95/slope 1.64 to
**+0.56/0.78/slope 1.33**, but misses the gate (signed <= +0.3, slope <= 1.3). The plan head is
calibrated (rows signed +0.6%, cells -0.6%, window r 0.884) and teacher-forced rows/cells are
0.998/0.999, yet notes over-generate by 10.8%. The remaining error is within-song row/cell
realisation: 1347618 generates 10.89 rows/bar under a 14.13 plan and 2.32 cells/row vs 1.49 human;
2163301 generates 16.61 rows/bar under a 10.16 plan; 1386965 generates 2.19 cells/row and 0.344
jack. On the old 8-song subset the formal model regresses (+0.81/1.04) versus v4a9 (+0.08/0.53),
so the directional result did not generalise. An oracle/plan-strength check (`13351589`) then showed
that rows are realisable (oracle 14.11 and 8.95; x4 14.60 and 9.77), but cells/jacks stay too high
and the star error remains (1347618 9.61, 1386965 6.64). Full numbers:
[EVALUATION.md](EVALUATION.md).

## 4. Interface decision: plan embedding

The plan reaches the decoder as a per-window projected embedding (`plan_proj`), replacing the
additive logit bias. It was selected by the oracle/implementation review, not by the failed
v4a/v4a.1 history. The interface is now trained at formal scale. It calibrates the head and the
global level, but the decoder still misses the plan within a window; the next step is the
row/cell-conditioning path, not another global-density run or another interface change.

## 4b. Repetition plan

The Tenkai loop is not a cache or sampling-parameter bug: no-cache, no-logit-adjust and top-k are
identical, while seed and temperature change it. It is a sharp mode of the decoder, amplified by a
density-only plan. The loop lies inside the masked DAgger prefix, so self-prefix training never
gets a loss on it. Priority order:

1. **Pattern metric**: add top-16 n-gram count/coverage to the audit; `ident_run`/`rep25` cannot
   see an alternating-chord cycle (Tenkai: 65, human 4). The 16 is a context window, not the loop
   period; report k=4/8/16/32 and coverage. This metric selects negative data but is not itself a
   loss.
2. **DAgger coverage**: use several cut points per song, including cuts inside loop regions, not
   only 50%/75%. This is the standard DAgger coverage argument (Ross et al., 2011; scheduled
   sampling, Bengio et al., 2015), but the current `self_pair` does not satisfy it.
3. **Repetition-aware training**: unlikelihood/contrastive penalties on repeated n-grams
   (Welleck et al., 2020), which directly target the mode that token CE leaves unpenalized.
4. **Decoding diagnostic**: an n-gram repetition penalty (as in ITGPT) to confirm the loop is
   breakable without changing the model; not a substitute for training.
5. **Row control and texture**: the per-window gate/per-window count loss from the plan section,
   plus cell/jack/hold calibration. Do not tune only the match weight.

**Implemented (2026-10-27):** `src/vc4k/repetition.py` provides the rhythm-aware top-k count,
union coverage, repeat coverage and loop-cut discovery; `audit_compare.py` prints pattern warnings
for human/base/ours; `self_pair` accepts an explicit cut and a generated-continuation negative;
`train_self_prefix.py` now samples `--self-cuts` random cuts plus loop cuts (`loop_cuts`), and
supports `--repeat-weight` with a contrastive human-vs-loop loss. The v4a10 formal run predates
these changes and still used the old 50/75% cuts/no repetition loss.

A 400-step/20-song debug (`13354856`) showed loop cuts alone reduce Tenkai's top-16 65→7 and
1347618's 66→9; contrast 0.2 reduces them to 1/2. The weight sweep (`13355379`) and 113-song
control (`13355548`) were not monotonic, but a **1000-step/113-song contrast run** (`13355624`)
removed both loops (Tenkai 65→4, 1347618 66→3) and put Tenkai at 4.53 vs 4.24. The extra held-out
check (`13355752`) shows star drift (2019520 10.02, 2170099 3.06), so this is still a debug, not a
formal result. The full-corpus screening (`13355888`, v4a15) then completed: 0/30 pattern warnings,
Tenkai/1347618/2019520/1677199 loops down to top-16 count 1, star abs 0.69/slope 1.05, but signed
+0.53 still misses the gate. This is the closest candidate. Next is plan authority (section 4c),
then current-policy prefix regeneration and a final DAgger round with the same repetition settings,
then the remaining signed-difficulty work. Do not promote the 20/113-song checkpoints.

## 4c. Plan authority (v4a16, in progress)

The v4a15 plan head is accurate (rows −3.1%, cells −2.7%, window r 0.882) but the decoder still
over-produces rows (predicted/zero tracking 1.055/1.050). The detached output-plan match loss was
already active at weight 0.5, so adding another loss is not the missing piece. The missing piece is
**authority**: the decoder can satisfy the match term near the plan's mean without moving.

The v4a16 step is a decoder-side control experiment, not a texture experiment:

1. `--plan-gain` scales `plan_proj(plan)` at inference and in training; 0/1/2/4 sweeps the signal
   without changing the checkpoint.
2. The expected-count term remains a decoder objective with a **detached** plan target. The plan
   head is not asked, through this term, to co-adapt its target to a decoder that ignores it; its
   own human-profile loss still trains the head.
3. If gain 2 improves row tracking, train a short fine-tune with gain 2 and the consistency term.
   If it does not, the next change is an interface change (FiLM or a plan token), not more
   channels.

Probe `13369507` (three worst songs, one seed): gain 2 improves mean produced/plan 1.169→1.006
and the slope/intercept 0.662/5.92→0.845/1.88, but stars do not follow (2163301 5.93→5.97,
1386965 6.16→6.23, 1677199 5.57→5.52). Gain 4 starts under-producing rows. The plan can control
rows; the remaining star error is cells/texture, not the plan scalar. Do not use a fixed
inference gain as the final controller.

## 5. Acceptance gates

1. **Causal**: predicted/rolled/zero/oracle intervention changes the output, with `rolled`
   clearly different from `predicted`.
2. **Level**: produced rows/bar within ~10% of the plan per song; per-window correlation better
   than v3 (mean r 0.571).
3. **No regression**: star signed <= +0.3, abs <= 0.95, slope <= 1.3; `ident_run` and one-hand
   runs inside the human band.
4. **No collapse**: notes, rows/bar, cells/row inside the human interquartile range.

## 6. Non-goals (for now)

- No inference-side density controller, post-hoc density scaling, or plan intervention at
  generation. A decoding repetition penalty is allowed as a diagnostic, not as the final fix.
- No style conditioning or latent steering.
- No budget-conditioned struct head; that was a hypothesis derived from the failed additive-bias
  analysis and is not adopted.
- Unlikelihood training was deferred until the clean base was measured; that condition is now met,
  so it is a candidate for the repetition fix, not a default.

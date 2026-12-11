# Plan: v5 stage2 and the report phase

> **Status 2026-12-11.** The model line is closed: **v5 stage2** is the production generator.
> v6/v7 are archived; the v5 DAgger stage was rejected. The next deliverable is the report/paper.
> This file records what is settled, what is deliberately left open, and how the writing phase is
> organised. The old v4 plan-head plan is preserved at [v4/PLAN.md](v4/PLAN.md).

## 1. Where the project is

| area | state |
| --- | --- |
| data | 16.4k chart corpus fetched; v5 trained on 1,854 charts with 1,500 MSD labels; 30 held-out sets |
| model | v5 stage2, 18.6M parameters, style + window-plan conditioning |
| evaluation | 15 + 15 held-out songs, 3-seed stage-1 audit, 6-song style sweep, MSD rescoring |
| product | CLI + local FastAPI panel, audio/chart modes, `.osz` packaging, min-gap repair |
| documentation | architecture/model card/index updated to v5 (this pass); v4 and v7 kept as history |

## 2. Settled decisions

1. **Timing is input, not inferred.** BPM/offset/meter come from the user or the source chart.
   This removes a detection failure mode and matches the product interface.
2. **Whole-song autoregressive decode**, one row per decoder step, no sliding window or prefill.
3. **Musical grid representation**: `R=48` positions per beat, `BAR/POS` + per-column state,
   joint `5^4` state head. Holds are authoritative at head/tail; bodies are informational.
4. **Difficulty is the osu star**, not MSD Overall. The seven MSD style dimensions are residual
   z-scores conditioned separately, so style and difficulty do not share a channel.
5. **Style is a conditioning path**, not a pooled auxiliary head. Masked values and FiLM are used
   so any subset of dimensions can be supplied.
6. **The window plan is local conditioning**, not a global density target. It is predicted from
   encoder memory per 8-bar window and injected at every decoder step.
7. **Automatic metrics are the evidence**, but they are not playability. The report must state
   that no large-scale human study was run.

## 3. Evidence summary

- Primary eval15 (seed 0): star abs **0.43**, signed -0.07, slope 0.95; MSD Overall abs 1.32;
  hold 0.218; `ident_run` 4.13/9; one-hand 2.67/6.5; `rep25` 0.064; 0/15 n-gram warnings.
- Second held-out eval15b: star abs 0.55, MSD abs 1.85, hold 0.181, `ident_run` 3.73/12,
  one-hand 2.53/5.0, `rep25` 0.096. Harder split; no collapse.
- Style: Jumpstream and JackSpeed usable at cfg=2 across songs; Stamina confounded with Overall;
  the other four dimensions not usable. Requested +/-2 is realised at ~30-33% amplitude.
- Repetition: inference min-gap repair removes the pathological same-column jack on the
  `2170099` case (star 5.52 -> 4.74, `rep25` .436 -> .116); it is not a full loop fix.
- Stage 3 DAgger failed (hold collapsed to 0.04-0.06); the cause was pathological self-generated
  prefixes, not a single loss term. It is documented, not hidden.

Full tables: [v5/EVALUATION.md](v5/EVALUATION.md) and [v5/EXPERIMENTS.md](v5/EXPERIMENTS.md).

## 4. Open technical work (optional, not blocking the report)

Ordered by expected value:

1. **Style absolute calibration.** The model follows direction but undershoots amplitude. A
   calibration/regression on the generated MSD residual, or a gain term per dimension, is the
   cheapest next experiment. Do not just widen the input range.
2. **Stage 3 with prefix filtering.** Filter cuts whose `ident_run` exceeds a threshold (8-12),
   keep only loop before/entry/correction points, and monitor hold every 100 steps. The earlier
   run failed because the prefix distribution was already degenerate.
3. **Data scale.** v7 (8k charts) did not beat v5 on the complete evaluation, so more data alone
   is not the answer. Try 8k with the v5 style normalization and stage-2 recipe before scaling.
4. **30-song audit** of v5 stage2. Currently only 15 + 15 held-out songs were audited.
5. **Human playability study.** Small blind A/B against human and Mapperatorinator; the earlier
   v0.5 blind test (2-2, mean rank 2.00 vs 2.25) is too small to carry the claim.
6. **Multi-difficulty `.osz` input.** The web panel currently picks the first sorted `.osu` in a
   package; a difficulty selector is a product fix, not a model change.

## 5. Report/paper plan

The paper is an empirical systems paper, not a new architecture claim. Proposed structure:

1. **Introduction** - charting is a structured, one-to-many generation problem; timing is given;
   playability and difficulty fidelity matter more than token F1.
2. **Related work** - GOCT, AutoOsu, Mapperatorinator, DDC/ITGPT, REMI/compound tokens; position
   the work as whole-song style-conditioned generation with local plan control.
3. **Task and representation** - grid, holds, timing interface, evaluation protocol.
4. **Model** - backbone, difficulty channel, masked 7D style FiLM, 8-bar window plan, training.
5. **Inference** - whole-song decode, hold guard, min-gap repair, packaging.
6. **Experiments** - eval15/eval15b, difficulty calibration, repetition, style sweep, ablations
   (v3 vs v5 stage1 vs stage2; v7 negative result; repair on/off).
7. **Product** - CLI/web, two input modes, latency, failure handling.
8. **Limitations** - automatic metrics, 1.8k training data, partial style control, no human study.
9. **Conclusion**.

Before writing, fix the remaining doc drift and freeze the figure/table set. Do not run new model
experiments unless a reviewer asks for a specific ablation.

## 6. Non-goals

- No new backbone or tokenizer for the report.
- No claim of state-of-the-art on a metric we did not measure.
- No public web deployment; the panel is SSH-tunnel-only.
- No variable-BPM generation in audio mode.

## 7. Historical pointers

- v4 plan-head line and failures: [v4/PLAN.md](v4/PLAN.md), [v4/ISSUE-V4.md](v4/ISSUE-V4.md),
  [v4/EVALUATION.md](v4/EVALUATION.md).
- v5 design proposal (including unimplemented ideas): [v5/PLAN.md](v5/PLAN.md).
- v5 experiment log: [v5/EXPERIMENTS.md](v5/EXPERIMENTS.md).
- v7 negative result: [v7/RESULTS.md](v7/RESULTS.md).
- version registry: [VERSIONS.md](VERSIONS.md).

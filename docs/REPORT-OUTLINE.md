# Report outline

Status: planning, 2026-12-11. This is the working outline for the final report/paper, not a draft.
The model is the primary contribution; the metric suite is an auxiliary instrument for model
development and is validated separately.

## 1. Research question

**Main RQ.** Can a single whole-song autoregressive model, using a musical-grid representation and
bounded attention, generate playable and difficulty-controllable 4K charts at a cost that scales
to full-length songs, and be competitive with Mapperatorinator?

**Sub-questions.**

- **RQ1 (long-form generation).** Does whole-song banded attention avoid windows and decoder
  pre-fill while keeping quality and reducing cost?
- **RQ2 (representation and decoding).** What do REMI-style bar-relative 1/48 tokenization, joint
  5^4 state decoding, and difficulty/window-plan conditioning contribute?
- **RQ3 (training and inference techniques).** Which of stage-2 plan authority, loop-aware
  DAgger + contrast, hold guard, and min-gap repair help, and when do they hurt?
- **RQ4 (diagnostics, auxiliary).** Can a compact failure-driven metric suite guide model
  iteration and correlate with human judgment better than per-cell F1 or audio-energy correlation?

Style control is **not** a main RQ. Style is trained as an auxiliary conditioning signal; the input
exists, but only Jumpstream and JackSpeed show a directional effect, with roughly 30-33% amplitude
realization. It is reported as exploratory/negative evidence.

## 2. Storyline

The model is the protagonist; metrics are the instrument panel.

1. **Build the model.** Whole-song banded transformer, REMI-style 1/48 grid, joint state decoding,
   conditioning, inference guards.
2. **Use diagnostics to find failures.** Per-cell F1 and audio-energy correlation do not capture
   loops, long same-column jacks, hold collapse, or difficulty drift. Lightweight metrics localize
   these failures, and the model/training is changed in response.
3. **Compare and validate.** Head-to-head with Mapperatorinator on held-out songs; ablations isolate
   architecture and technique contributions; a single-rater blinded pilot checks the human side.

Do not split the paper into a "model chapter" and a "metrics chapter". The metric material is split
by role:

- **Section 5** defines the metrics and records the failure -> metric -> intervention trace.
- **Section 6** validates the metrics and reports the system comparison.

## 3. Contributions

### C1: Whole-song architecture and representation (primary)

- REMI-style, bar-relative **1/48-beat** grid (BAR/POS) that represents triplets, 32nds, and
  meter changes; no raw 10 ms time quantization.
- **Banded self- and cross-attention** over the whole song, with a per-row local band and per-bar
  global anchors; no sliding windows and no decoder pre-fill.
- **Chunked-union SDPA** cross-attention kernel: bounded span and near-linear cost.
- **Joint 5^4 state head** instead of four independent marginals; removes random chord shapes
  and spurious jacks.
- 18.6M parameters, fixed-length whole-song decode with KV cache.

### C2: Training and inference techniques

- Stage 1 teacher-forced training; stage 2 plan-authority fine-tune with plan dropout.
- Loop-aware **DAgger + contrastive repetition**: effective on loops in the v4 line, but shown to
  collapse holds when applied naively to v5 stage 3. The negative result is part of the technique
  contribution.
- **Min-gap inference repair** derived from human same-column gap statistics.
- Hold guard and fixed-length decoding.
- **Early-BAR gate** that prevents a non-empty bar from closing before a configurable fraction
  of its span; improves bar coverage without forcing empty bars to fill.
- Style conditioning as an auxiliary signal; no validated style-control claim.

### C3: Controlled comparison with Mapperatorinator

- 30 held-out songs, same audio/timing and target star.
- Automatic: star error, MSD, hold, repetition, one-hand runs, density.
- Cost: wall time and memory. Preliminary 5-song latency bench (v4a21, not v5) showed 2.1-4.0x
  speedup; this must be rerun with v5.
- Human: blinded pilot now; full multi-participant study in future work.

### C4: Diagnostic metrics (auxiliary)

- A compact suite covering alignment, density, pattern legality, repetition, difficulty, and
  (exploratory) style.
- A failure -> metric -> intervention trace showing how diagnostics changed the model.
- Relation to ChartGenEval's dimension-specific, corruption-tested evaluation; ours is lighter,
  model-development-oriented, and includes playability constraints.
- No claim that a metric score is sufficient for quality.

## 4. Section plan

### 1. Introduction

- 4K charting is one-to-many, long-form, and judged by playability, consistency, expressiveness,
  and control.
- Two problems: whole-song generation without seams, and proxies that disagree with players.
- Thesis: a whole-song musical-grid model plus targeted diagnostics.
- Contributions.

### 2. Related Work

- 2.1 Frame classification: DDC, AutoOsu, GeneLive!.
- 2.2 Sequence generation: GOCT, Mapperatorinator.
- 2.3 Bipartite/two-stage: DDC -> DDCL -> ITGPT.
- 2.4 Diffusion and dense non-autoregressive models.
- 2.5 Representation and long-form context: REMI, compound tokens, GOCT 1/48 grid,
  Mapperatorinator 10 ms time-shift, banded attention.
- 2.6 Conditioning: difficulty scalars, mapper/style descriptors, CFG.
- 2.7 Evaluation: GOCT stratified F1, Mapperatorinator FID, ChartGenEval six-question framework;
  gap: no standard benchmark linking automatic diagnostics to human playability.

### 3. Model

- 3.1 Audio front-end: beat-aligned log-Mel, multi-rate conv stem.
- 3.2 Tokenization: bar-relative 1/48 grid, BAR/POS, per-column states, no EOS.
- 3.3 Backbone: banded encoder/decoder, RoPE, per-bar anchors, chunked-union SDPA, complexity.
- 3.4 Joint 5^4 state head: motivation and difference from independent marginals.
- 3.5 Conditioning: difficulty; 8-bar window plan; style FiLM as auxiliary.
- 3.6 Inference: whole-song KV cache, hold guard, early-BAR gate, min-gap repair.

### 4. Training

- 4.1 Stage 1: teacher-forced CE, alignment decay.
- 4.2 Stage 2: plan authority, plan teacher schedule, plan dropout.
- 4.3 Loop-aware DAgger + contrast: data, cuts, loss; what worked and what failed.
- 4.4 Negative results:
  - plan-head conditioning did not become a reliable control;
  - DAgger can collapse hold because self-generated prefixes contain pathological jacks;
  - more data/steps alone (v7 8k, v5 stage2 2k) did not improve the full evaluation;
  - style control only directional.

### 5. Evaluation and Diagnostic Feedback

- 5.1 Protocol and data split: 15 + 15 held-out songs, seeds, difficulty matching.
- 5.2 Metric suite: definitions in text, formulas and edge cases in appendix. Grouped table:
  rhythm/alignment, density, pattern legality, repetition, difficulty, style.
- 5.3 Failure -> metric -> intervention trace: one table, not five case-study subsections.
- 5.4 Relation to ChartGenEval: six dimensions, corruption testing, wrong-way proxies.
- 5.5 Human evaluation: single-rater blinded pilot now; full study in future work.

### 6. Experiments

- 6.1 Main comparison: v5 stage2 vs Mapperatorinator v32, 30 held-out songs, automatic metrics,
  speed, blinded pilot.
- 6.2 Ablations: joint vs independent state head; banded vs dense; whole-song vs windowed;
  plan/style on/off; DAgger+contrast; min-gap repair on/off; data scale.
- 6.3 Metric validation: corruption tests (loop, min-gap violation, hold removal, timing shift)
  and correlation with pilot ratings.
- 6.4 Pilot expert evaluation: rankings, failure audit, caveats.
- 6.5 Qualitative failure analysis: 2-3 representative songs (loop, hold, min-gap, difficulty).

### 7. Discussion and Limitations

- Metrics are diagnostics, not quality; human preference is the final arbiter.
- Single-rater pilot is not a population study.
- 1.8k training charts; style amplitude compressed; variable BPM not covered.
- Mapperatorinator comparison needs a final v5 rerun.

### 8. Conclusion

- Bounded claim: a whole-song musical-grid model is competitive on automatic metrics and cheaper;
  diagnostics explain where it fails; human validation is preliminary.

## 5. Metric suite (Section 5.2)

| Group | Metrics | Role |
| --- | --- | --- |
| Rhythm/alignment | subdivision-stratified F1, onset F1, audio-energy correlation, grid phase | diagnostic |
| Density | notes, rows/bar, cells/row, density sd | diagnostic |
| Pattern legality | jack rate, one-hand run, min-gap, hold validity/fraction | hard constraint / diagnostic |
| Repetition | ident_run, rep25/50, top-16 n-gram count/coverage | diagnostic / training signal |
| Difficulty | star signed/abs/slope/corr, MSD Overall | model selection |
| Style (exploratory) | 7D MSD residual | analysis only |

Only explain the non-obvious parts in the main text: why ident_run misses alternating loops and
why top-16 n-grams are needed; how one-hand runs and min-gap are defined; why star and MSD are
different scales; how the 7D MSD residual is normalized. Put exact formulas in the appendix.

## 6. Negative results (Section 4.4)

1. **Plan-head conditioning.** Hidden projection was dead; additive bias was one-sided and weak;
   oracle plans did not reliably control cells or star. A plan head can be accurate without being
   used by the decoder.
2. **DAgger + contrast.** v4a15 reduced loops (Tenkai 65 -> 1), but v5 stage 3 collapsed hold from
   0.218 to 0.04-0.06 because the prefix pool already contained pathological jacks. Filtering
   prefixes is required.
3. **Scaling data/steps.** v7 with 8k charts and 8D style looked competitive on 3 songs but was
   worse on the full 15-song evaluation. Extending v5 stage 2 from 1k to 2k steps also degraded
   star/hold/ident.
4. **Style control.** Only Jumpstream and JackSpeed are directional across songs; the requested
   +/-2 residual is realized at ~30-33% amplitude; Stamina is confounded with Overall.

## 7. Human evaluation (Section 5.5)

### Pilot (executed)

- One rater (author), single-blind labels, randomized A/B/C order.
- 15 held-out songs, three charts per song: human, Mapperatorinator, ours.
- Ratings: overall rank, playability, pattern quality, repetition, jack/hand strain, hold
  handling, sync, would-play-again. Difficulty match is **not** rated by the human; it is computed
  from osu star and MSD.
- Report descriptive statistics and qualitative failure audit only; no significance claims.

### Full study (future work)

- 10-15 experienced 4K players, 30 held-out songs, balanced Latin square.
- Pairwise preference, playability, pattern quality; Bradley-Terry or mixed-effects analysis.
- Metric-human correlation, inter-rater agreement, per-song failure analysis.

## 8. Open items

- Rerun the Mapperatorinator comparison with v5 stage2 on 30 held-out songs.
- Build the blinded A/B/C packages and questionnaire (template in
  [BLIND-TEST-QUESTIONNAIRE.md](BLIND-TEST-QUESTIONNAIRE.md)).
- Decide whether to include GOCT/AutoOsu as baselines or only cite them.
- Freeze the final metric table and appendix formulas before drafting.

# Versions

Registry of every model version, its status, and why. This is the lookup table for "is this
checkpoint usable?"; the issue record for a failure is linked where one exists.

## Status legend

| Status | Meaning |
|---|---|
| **Current** | Recommended for its purpose today. |
| **Head artifact** | A trained component, not a coupled generator. Use only as an initialisation. |
| **Deprecated** | Valid evidence, but the interface/regime is superseded; do not train or generate with it. |
| **Abandoned** | Experiment stopped; no usable result or checkpoint. |
| **Invalid** | Run is unusable because of a code bug (fix status noted). |
| **Evidence only** | Produced a measurement/diagnosis, not a model. |
| **Candidate** | Trained coupled generator, but not yet recommended because an acceptance gate fails. |
| **Archived** | Historical baseline, superseded. |

## Registry

| Version | Date | Git ref | Checkpoint | Status | What it is / why |
|---|---|---|---|---|---|
| **v5 stage2** | 2026-12-09 | `milestone/2026-12-10-v5-stage2` | **`v5_stage2.pt`** | **Current** | 7D normalized-MSD style, 1.8k charts, stage1 10k + stage2 1k. Full eval15: star abs 0.43, MSD abs 1.32, hold 0.218, ident 4.13/9, one-hand 2.67/6.5, rep25 0.064. Second held-out set: 0.55/1.85/.181/3.73/2.53/.096. **Production generator.** |
| v5 stage1 10k | 2026-12-09 | commit `6c4c3a4` lineage | `v5_stage1_10k.pt` | Archived | Base for v5 stage2; 15-song star abs 0.45, hold 0.127, ident 6.53/16, one-hand 4.21/10.4. |
| v5 stage3 | 2026-12-09 | uncommitted | `v5_stage3.pt` | Archived | DAgger + contrastive repetition, 4k steps. Hold collapsed to 0.04-0.06 and ident/one-hand regressed; rejected. Diagnosis: self-generated prefixes already contained pathological jacks. |
| v6 stage1 8k | 2026-12-10 | tag `v6-stage1` | `v6_stage1_8k.pt` | Archived | Same architecture, raw 7D style. Style embedding dead (~0.02 norm); base quality did not beat v5 stage2. |
| v7 stage1 8k | 2026-12-10 | tag `v7-8k` | `v7_stage1_8k_step8000.pt` | Evidence only | 8D style (7 normalized MSD + hold ratio), 8k charts. 3-song star abs 0.23, MSD abs 1.11; better than v5 stage1, tied with v6 stage1. |
| v7 stage2 400 | 2026-12-10 | `milestone/2026-12-10-v5-stage2` | `v7_stage2_8k_step400.pt` | Archived | 2k-step stage2, best v7 full-eval15 checkpoint: star abs 0.58, MSD abs 2.47, hold 0.162, ident 5.53/15, one-hand 3.67/8.5, rep25 0.129. Worse than v5 stage2. |
| v7 stage2 2k | 2026-12-10 | `milestone/2026-12-10-v5-stage2` | `v7_stage2_8k.pt` | Archived | Full eval15 collapse: star abs 0.71, MSD abs 2.76, hold 0.114, ident 7.93/23, one-hand 4.78/27.7, rep25 0.151. |
| v1.0 (v3) | 2026-10-23 | `bf971e8` | `v3.pt` | Archived | RoPE, 6+6, cross-band 128, difficulty reweight. Superseded by v5 stage2. |
| v4a.4 (events) | 2026-10-25 | uncommitted | `v4a4_planlevel_events.pt` | **Head artifact** | 8-bar plan head trained on frozen v3. Historical head artifact; v5 does not use it. |
| v4a.7-dbg | 2026-10-26 | uncommitted | `v4a5_dbg.pt` | **Evidence only** | 40-step/6-song self-prefix smoke: plan path causal and holds fixed, level unresolved; not a generator (ISS-V4-07). |
| v4a.8-dbg | 2026-10-26 | uncommitted | `v4a6*_match*.pt` | **Evidence only** | Plan-match debug arms: expected-density matching alone did not solve level; head drift and sampling gap; not a generator (ISS-V4-07). |
| v4a.9-dbg | 2026-10-26 | uncommitted | `v4a7_match_long.pt` | **Evidence only** | 300-step/20-song self-prefix + match + slow head LR: beats v3 on stars/loops, under-generates rows/notes; not a generator (ISS-V4-07). |
| v4a.10-dbg | 2026-10-26 | uncommitted | `v4a8_embed.pt` | **Evidence only** | 300-step plan-embedding short run: logit bias removed; star abs 0.62, but 2170099/oracle unchanged and cells still low; not a generator (ISS-V4-07). |
| v4a.11-dbg | 2026-10-26 | uncommitted | `v4a9_embed_iter2.pt` | **Evidence only** | 3000-step iterative DAgger with current-policy prefixes: star +0.08/0.53, 2170099 fixed, 1677199/holds remain; not a generator (ISS-V4-07). |
| v4a.12-formal | 2026-10-26 | uncommitted | `v4a10_embed_formal.pt` | **Candidate** | 8k-step full-corpus DAgger: 30-song star +0.56/0.78 vs v3 +0.74/0.95, slope 1.33; plan head calibrated but decoder misses per-song rows/cells. Not gate-passing (ISS-V4-07). |
| v4a.13-dbg | 2026-10-27 | uncommitted | `repetition_debug/cuts.pt`, `contrast.pt` | **Evidence only** | 400-step/20-song loop-aware DAgger: cuts 65/66→7/9 loops, contrast 0.2→1/2; Tenkai star overshoots. Directional only; not a generator (ISS-V4-08). |
| v4a.14-dbg | 2026-10-27 | uncommitted | `repetition_100/*.pt`, `repetition_long/contrast.pt` | **Evidence only** | 113-song controls: 400-step contrast is mixed; 1000-step removes Tenkai/1347618 loops (65→4, 66→3) but held-out stars drift (2019520 10.02, 2170099 3.06). Not a generator. |
| v4a.15-formal | 2026-10-27 | `v0.6-v4a15` | `v4a15_embed_formal_rep.pt` | **Candidate** | Full-corpus loop-aware DAgger: 30-song star +0.53/0.69, slope 1.05, 0/30 pattern warnings; signed > 0.3 still misses the gate. Closest candidate. |
| v4a.16-dbg | 2026-10-27 | `v4a16-plan-control` | same v4a15 checkpoint | **Evidence only** | Plan-authority probe: gain 2 improves produced/plan 1.169→1.006 and slope/intercept 0.662/5.92→0.845/1.88, but stars do not follow; decoder row control exists, texture remains (ISS-V4-09). |
| v4a.20-dbg | 2026-10-30 | uncommitted | `v4a20_census150.pt` | **Candidate** | 900-step plan-free fine-tune on 150 hard prefixes; 15-song/3-seed star +0.32/0.78, slope 1.19, `ident_run` max 20.7 (4.3/15 songs ≥8 vs human 1/15), hold 0.062. Step-300 is worse, so the ident tail is not overfitting. Not gate-passing. |
| v4a.21-dbg | 2026-10-31 | uncommitted | `v4a21_census400_step450.pt` | **Candidate** | 600-step plan-free fine-tune on the 400-song pool, contrast before/entry/inside only. Best checkpoint is **step 450**: 15-song/3-seed star -0.06/0.46, slope 1.04; `ident_run` max 6.3 (0.33/15 songs ≥8); hold 0.088; one-hand 2.69. Step 600 has a seed-2 50-row loop on 1677199; step 450 does not. Hold still below human 0.242. |
| v4a.6 (blend) | 2026-10-25 | uncommitted | none | **Abandoned** | Target-rate blend / direct role; deleted. |
| v4a.5 (DAgger) | 2026-10-25 | uncommitted | `v4a5_selfprefix*.pt` | **Invalid** | Self-prefix run with two code bugs; code fixed, run discarded. |
| v4a.3 | 2026-10-23 | `f9727d7` | `v4a_plan.pt` snapshots | **Evidence only** | Count diagnostics, struct-bias control, self-prefix probe. |
| v4a.1 | 2026-10-23 | `1b03e23` | `v4a1_*` | **Deprecated** | Logit bias + joint training. Valid evidence: bias active but too weak (ISS-V4-02). |
| v4a | 2026-10-23 | `2536347` | `v4a_plan.pt` | **Deprecated** | Hidden injection + joint training. Valid evidence: path dead (ISS-V4-01). |
| v0.5 (formal5 + ft1500) | 2026-10-19 | `v0.5-formal5-ft1500` | `ft_f5_step001500.pt`, `formal5.pt` | **Archived** | Joint state head, banded cross-attn v2, whole-song. v3 warm start. |
| v0.4 (formal4) | 2026-10-14 | `v0.4-formal4-hold-guard` | `formal4_15000.pt` | **Archived** | Hold guard, `.osz`, lazer v128. |
| v0.3 (formal3) | 2026-10-12 | `v0.3-formal3-alignment` | `formal3.pt` | **Archived** | Supervised cross-attention alignment, time embedding. |
| v0.2 (formal2) | 2026-10-11 | `v0.2-formal2-baseline` | `formal2.pt` | **Archived** | Whole-song, banded self-attention, KV cache. |
| v0.1 (initial) | 2026-10 | - | - | **Archived** | Stage 0 GOCT, tokenizer, audio front-end, first model. |

## What to use

- **Generation:** **`v5_stage2.pt`**.
- **Experiments only:** `v7_stage2_8k_step400.pt` / `v7_stage1_8k_step8000.pt`; do not use for
  base-quality production.
- **Historical v4 artifacts:** `v4a4_planlevel_events.pt` is a head, not a generator; the
  decoder in that checkpoint was frozen. It is not used by v5.
- **Closest formal candidate:** `v4a15_embed_formal_rep.pt` (v4a.15). It fixes the
  pattern-loop gate (0/30 warnings), improves star abs/slope to 0.69/1.05, and only misses the
  signed <= +0.3 gate. Still not the final generator.
- **v5 initialisation:** `v4a21_census400_step450.pt` (v4a.21 step 450) seeded v5.
  15-song/3-seed star -0.06/0.46, slope 1.04, `ident_run` max 6.3, hold 0.088. It is the first
  checkpoint to pass the repetition and difficulty gates; hold is still low. Step 600 is not
  preferred (seed-2 50-row loop on 1677199).
- **Do not use:** `v4a_plan.pt` (hidden path dead), `v4a1_*` (bias too weak),
  `v4a5_selfprefix*.pt` (invalid run), any v4a.6 artifact (none kept), `v4a5_dbg.pt`
  `v4a6*_match*.pt`, `v4a7_match_long.pt`, `v4a8_embed.pt`, `v4a9_embed_iter2.pt` (debug smoke), and
  `v4a10_embed_formal.pt` and `v4a15_embed_formal_rep.pt` as final generators (candidates;
  ISS-V4-07).

## Version details

### v4a (deprecated interface)
Plan profile + zero-initialised hidden projection, 3000-step joint fine-tune. The projection never
left zero; the plan was inert. Evidence: ISS-V4-01. Do not resume this interface.

### v4a.1 (deprecated interface)
Logit-aligned bias, one scale per channel, joint training. Causally active but one-sided and too
weak on the v3 decoder. Evidence: ISS-V4-02.

### v4a.3 (evidence only)
Diagnostics: count control, struct-bias control, self-prefix probe. No model was accepted from this
round.

### v4a.4 (current head)
Head-only calibration on frozen v3: window Huber + chart-level loss, events target. Rows/bar error
8.9%, events/row 9.6%, window r 0.831/0.737. The head is the current artifact; the decoder must be
trained with it for a coupled model.

### v4a.5 (invalid)
DAgger / self-prefix fine-tune. Two bugs invalidated the run: the state CE was divided by T instead
of `COLUMNS`, and the teacher-forced half had no plan. Fixed; the run was discarded (ISS-V4-04).

### v4a.6 (abandoned)
Target-rate blend and direct-role decode. Deleted: it did not realise the plan rate and was a
diagnostic, not a design.

### v4a.12 (candidate)
Formal 8000-step DAgger on 16,290 teacher charts plus 1,000 current-policy prefixes; plan
embedding, match 0.5, plan-head chart-level 1.0, slow encoder/head LR. The 30-song audit gives star
+0.56/0.78 (v3 +0.74/0.95), slope 1.33, notes +10.8% vs human; teacher-forced rows/cells 0.998/0.999
and plan head rows +0.6%/cells -0.6%. The remaining error is per-song row/cell realisation, not
global calibration. Oracle fixes rows but not cells/star; see probe `13351589`. Not recommended as
final; see ISS-V4-07 and EVALUATION.md.


### v4a.13 (evidence only)
Loop-aware DAgger check from v4a10: 400 steps on 20 songs, six random plus loop cuts, optional
contrastive repeat weight 0.2. Cuts alone reduce the top-16 loop count 65→7 (Tenkai) and 66→9
(1347618); contrast 0.2 reduces them to 1/2. Tenkai's star moves 4.51→5.32, so the weight needs a
0.05/0.1 sweep and an old-cut control; these checkpoints are not generators.

### v4a.15 (candidate)
Full-corpus loop-aware DAgger: 16,295 teacher charts, 1k v4a9 prefixes, loop cuts, contrast 0.2,
10% loop-prefix oversampling. 30-song star +0.53/0.69, slope 1.05, 0/30 repetition warnings;
Tenkai/1347618/2019520/1677199 loops reduced to top-16 count 1. Signed +0.53 still misses the gate;
the plan path remains weak. This is the closest candidate, not a final generator.

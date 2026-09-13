# Project Miniese Architecture

> This document is the technical design document, aimed at developers and AI agents. It describes the
> system's technical implementation and is expanded and refined progressively during development.
>
> **Status: initial draft.** Companion docs: `LITERATURE-REVIEW.md` (rationale; its **§7 is the
> authoritative tokenizer spec**), `LITERATURE-NOTES.md` (per-paper notes), `AGENT-WORKFLOW.md`
> (process), `DEVELOPMENT-LOG.md` (running decisions/problems).

---

## 1. Goal and scope

Generate a **4-key osu!mania chart** from audio. Timing (BPM / offset / meter / sections) is
**provided as input**, never detected. Success = match or beat Mapperatorinator and GOCT on
playability and quality, and produce a usable tool. Novelty is not required; **limited compute is a
hard constraint**.

**Non-goals for Stage 1:** non-4K keymodes; audio-based timing detection; polyrhythm.

## 2. Task definition

**Input**

- mono audio;
- the timing schedule from `.osu` `[TimingPoints]`: ordered uninherited points
  `(time, BPM, meter)` plus offset;
- conditioning: difficulty (star rating); style knobs (later stage).

**Output**

- a chart as a sequence of grid rows on the musical grid of `LITERATURE-REVIEW.md` §7, rendered to a
  playable `.osu` mania file.

**Key constraint:** timing is supplied at train and test time, so we never detect structure. This
matches AutoOsu's interface and Mapperatorinator's `in_context=[TIMING]`.

## 3. Data

**Source:** osu!mania 4K beatmapsets + audio. GOCT splits
(`external/goct_ismir2023/data/{train,valid,test}.json`) list beatmapset IDs/filenames only; raw
`.osu`/audio must be obtained separately. Mapperatorinator points at the HF dataset
`project-riz/osu-beatmaps`.

**Parsing:** reuse GOCT's `osu-to-ddc` parser — it already reads `meter` and computes
bar/position correctly (see `LITERATURE-REVIEW.md` §7.1 for verified citations).

**Filters (to finalize):**

- 4K only, confirmed mania;
- tempo-change / meter-change inclusion: we support both by construction; GOCT excluded off-beat
  tempo changes. Decide whether to filter or keep;
- difficulty labels from the osu star rating; style labels later from `rosu-pp` skillsets.

## 4. Representation

Authoritative spec: `LITERATURE-REVIEW.md` §7. Summary:

- bar-relative metric grid at **R = 48 positions per beat** (matching GOCT, so 32nd notes are exact);
- one decoder step = one row: `{BAR_n, POS_p, EOS}` discrete head + **4 per-key state heads** over
  `{none, tap, hold-head, hold-body, hold-tail}`;
- `TS` (meter) is **input conditioning**, not a generated token;
- holds: `head`/`tail` authoritative, `body` informational; `body` emitted at each bar
  boundary inside a hold.

## 5. Audio front-end

**Baseline:** beat-aligned mono log-Mel (GOCT: 80 bins, FFT/window 512, hop = 1/48 beat).

**Our departure:** add a **multi-rate / hierarchical conv stem** (wav2vec2-style) so the transformer
runs at a lower rate while retaining local onset detail; this is what makes a longer context
affordable.

**Ablation:** Mel vs MERT vs Mel+MERT fusion.

**Framing:** chunk the song into aligned windows of a fixed number of **bars** (Stage 1: 8 bars;
see §6) and feed the timing schedule as conditioning. Sizing in bars keeps the musical context per
sample constant across tempo and meter.

## 6. Model architecture

**Stage 1 (reference GOCT):** encoder–decoder transformer, small. GOCT used 3 + 3 layers, hidden 256,
8 heads; larger models did not help. Encoder over beat-aligned audio features; decoder autoregressive
over the row schema of §4.

**Conditioning:** difficulty + BPM/meter/offset schedule. The conditioning *interface* (prefix tokens
vs FiLM/AdaLN) affects the model signature and must be fixed early even though style conditioning is
implemented at Stage 4.

**Long context (decided):** a **sliding window of 8 bars** with overlap (GOCT: ~1.5 s / 4 beats).
Window size is measured in **bars, not seconds**, so the musical context per sample is constant
across tempo and meter.

- 8 bars of 4/4 = 32 beats = 1536 frames at 1/48 resolution (≈384 tokens after a 4× conv stem) —
  cheap enough for a flat encoder, so no hierarchy is needed yet.
- Continuity across windows: overlap plus a bounded decoder prefix of previously generated rows.
- The **ITGPT-style hierarchical encoder is deferred**: its payoff is at much longer contexts
  (>16–32 bars) and it adds substantial complexity.
- Open sub-item: ablate 8 vs 16 bars.

**Output heads:** discrete `BAR/POS` head + 4 per-key state heads. Keep the placement step
swappable for a one-shot bipartite variant (§7.5).

## 7. Training

- **Objective:** cross-entropy per head; label smoothing (GOCT used 0.02).
- **Class imbalance:** subdivision weighting (ITGPT: downbeat/16th ×2, triplet/24th ×1.5, other ×0.5).
- **Conditioning fidelity:** optional ITGPT-style diagnostic networks (predict difficulty/BPM back
  from the generated chart; add the error to the loss).
- **Difficulty:** auxiliary density/difficulty loss to address the known sparse / low-difficulty
  failure mode.
- **Augmentation:** mirror symmetry (×4) (DDC / ITGPT).
- **Pretraining:** pretrain on osu!mania, then fine-tune to benchmarks (GOCT).
- **Optimizer:** Adam; start from GOCT's settings (lr 2e-4, bs 32, 10 epochs) and tune.

## 8. Inference

- Autoregressive decoding with monotonic `BAR`/`POS` masking.
- Long-form: windowed generation with overlap; previous rows as decoder prefix.
- Post-processing: head/tail hold pairing with the repair rules of §7.4; validity and density checks.
- Output: an `.osu` mania file.

## 9. Evaluation

- GOCT-style stratified micro-F1 (per subdivision, incl. 24th/32nd) + the column-exact counter.
- A difficulty regressor for conditioning fidelity.
- A style classifier (later stage).
- Playability heuristics / a learned playability model.
- Human A/B against GOCT / AutoOsu / Mapperatorinator.

## 10. Staged plan

    Stage 0  Reproduce GOCT as the baseline
    Stage 1  Our audio front-end + 8-bar sliding-window context + our tokenizer (bar-relative grid, per-key heads)
    Stage 2  Musical position: tempo / meter change + triplets (folded into Stage 1 schema; validate here)
    Stage 3  Difficulty fidelity + sparse-chart handling
    Stage 4  Style control (conditioning first; latent steering if needed)
    Stage 5  Polyrhythm, long-form consistency, playability

## 11. Open questions

1. Context length: 8 vs 16 bars (ablation). Revisit a hierarchical encoder only if we exceed ~16–32 bars.
2. Single-model sparse AR vs bipartite placement + selection (see §7.5).
3. True 32nd-and-finer frequency → whether to add a PerTok-style sub-grid.
4. Per-key heads vs joint action token — ablation.
5. Conditioning interface: prefix tokens vs FiLM, and its style-control extension.
6. Sparse low-difficulty handling.
7. Playability evaluation.
8. Mel vs MERT vs both.

## 12. Document map

| Doc | Role |
|---|---|
| `ARCHITECTURE.md` | this file — technical design |
| `LITERATURE-REVIEW.md` | literature mapping; **§7 tokenizer spec**, §5b context, §5c metrics, §6b positioning |
| `LITERATURE-NOTES.md` | per-paper reading notes and adjacency map |
| `BRAINSTORM.md` | early ideation (non-authoritative) |
| `CHANGELOG.md` | important changes |
| `NOTE.md` | current progress / short-term TODOs |
| `DEVELOPMENT-LOG.md` | running decisions, problems, temporary TODOs |
| `GOCT-INFERENCE.md` | how to run GOCT (Stage 0) inference on one song |
| `AGENT-WORKFLOW.md` | agent workflow and conventions |

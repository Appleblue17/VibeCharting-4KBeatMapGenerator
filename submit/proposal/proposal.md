<!--
--- Guideline ---
Submit a proposal as a one-page pdf. Provide an outline of your plan for the project and questions you will
investigate / analysis you'll conduct in the course of it. It may help to define a set of hypotheses you will
test. An integral aspect of the proposal is to define a project idea that is both realistic and ambitious in
scope. Its content can be considered as an extended version of the abstract with more details of
introduction, research goals, research methods, research contributions, and expected research outcomes.

Format: Use the NeurIPS formatting. This markdown file is a draft of the proposal and should be later rewritten in LaTeX.
Keep the final PDF to one page. Sections after the appendix marker are supplementary and may extend beyond one page.
-->

# VibeCharting: Whole-Song Generation of High-Quality 4K Beatmaps with a Banded-Attention Transformer

*Hao Luo — Hong Kong University of Science and Technology (Guangzhou)*

## 1. Introduction

Rhythm games challenge players to interact with music through precisely timed input, and there is growing interest in using generative AI models to automatically generate the note sequences known as *beatmaps* or *charts*.

However, automating charting is never a trivial task: charts are one-to-many and judged qualitatively, and a good beatmap must combine musical judgement with knowledge of game mechanics. A good beatmap is **playable** (its onsets align with the beat, with no impossible patterns), **consistent** (it reflects the structure of the music and maintains its difficulty), and **expressive** (it captures the mood, emotion, and style of the song).

In this project, we focus on 4K vertically scrolling rhythm games, which involve only four tracks and two note types (tap and hold), and ask: **can one model generate 4K charts that are playable, consistent, and controllable in difficulty and style?**

## 2. Related Work and Gap

Prior chart generation falls into four families — frame classification, sequence generation, bipartite/two-stage, and diffusion — whose trade-offs we detail in Appendix A. Three gaps remain. (i) **No global context without windows:** no charting model both sees the whole song and avoids seams and decoder pre-fill. (ii) **Support for fine subdivisions and meter changes is weak:** REMI's Q=16 grid cannot express triplets and GOCT's 24th-note F1 is only 26.3%. (iii) **No style/skillset control and no playability metric:** per-cell F1 says nothing about whether a chart is playable or musical.

## 3. Research Questions and Hypotheses

- **RQ1** Can a single whole-song model generate charts that are playable, consistent, and expressive?
- **RQ2** Does a continuous whole-song decoder with a *bounded attention span* beat windowed generation in quality and cost?
- **RQ3** Can difficulty and style/skillset be controlled without degrading quality?
- **H1** Local-band attention plus global per-bar summaries captures phrase/section structure that
  windowed models cannot, at ~linear cost.
- **H2** A bar-relative 1/48 grid with per-key state heads represents triplets and mixed subdivisions and raises fine-subdivision F1 without hurting quarter/8th F1.
- **H3** Difficulty conditioning yields monotone note density and a matching regressor score.
- **H4** Style knobs (density/jack/stream/tech) are steerable while preserving playability.

---

# Appendix

## A. Prior Work in Detail

Automatic charting is approached in two broad ways: as **image generation** (a chart is a 2D piano-roll to be denoised) or as **sequence generation** (a chart is a token sequence, as in machine translation). Concretely, prior work falls into four families, each with a distinct trade-off:

- **Frame classification** (DDC, AutoOsu, GenéLive!) predicts an event per audio frame but suffers from class imbalance and density drift. It is simple, processes the whole song, and is fully parallel, but misses fine notes and has no timing prior.
- **Sequence generation** (GOCT, Mapperatorinator, REMI-style models) predicts musical-grid tokens, but its context is limited. GOCT sees only ~1.5 s of audio and cannot model phrases, while Mapperatorinator overlaps windows and pre-fills the decoder, which creates seams, recomputes audio, and trains on its own outputs.
- **Bipartite / two-stage** methods (DDC→DDCL→ITGPT) separate one-shot placement from autoregressive selection. Decoupling placement from selection allows for high recall, but selection is capped by placement errors and a fixed step vocabulary.
- **Diffusion / dense non-autoregressive** (osu-diffusion; Mittal et al.) works on dense piano-rolls and supports inpainting and editing, but is slow, weak on long-form coherence, and a poor fit for the one-to-many, pattern-choice nature of charting.

## B. Plan and Analysis

We treat the problem as a translation from audio to a musical-grid sequence and build a **whole-song, bar-relative, per-key-state seq2seq model** with a bounded attention span. Our approach departs from prior work in three ways: (i) a **whole-song continuous decoder with a bounded attention span** replaces both fixed local context and window/pre-fill generation; (ii) a **bar-relative 1/48 grid with per-key state heads** replaces the coarse grid, so triplets, mixed meter and arbitrary chords are representable; and (iii) **difficulty and style become explicit, steerable controls** validated by diagnostics rather than a single scalar.

Concretely, one decoder step produces one musical row on the **1/48-beat grid**, with **four per-key state heads** over `{none, tap, hold-head, hold-body, hold-tail}`; `EOS` is excluded and decoding is fixed-length, ending at the last bar.

Beat-aligned log-Mel (80 bins, hop of 1/48 beat) is compressed by a wav2vec2-style multi-rate conv stem (~4–6 tokens/beat) and encoded once for the whole song by a transformer with **banded self-attention** (a **local audio window** plus one globally attended summary per bar), and the decoder is one continuous causal pass over the rows, so there are no windows, pre-fill, or seams.

We train on the HuggingFace `project-riz/osu-beatmaps` corpus (16,400 mania-4K charts) with per-head cross-entropy, subdivision/state weighting, mirror augmentation, and an ITGPT-style difficulty-diagnostic loss, and we sample at inference rather than decoding greedily.

The plan is to (1) scale the model on the full corpus and stabilize the decode loop with a length head and scheduled sampling; (2) validate the schema on triplets and tempo/meter change and tackle difficulty fidelity and sparse low-difficulty charts; (3) add style conditioning via conditioning tokens and inference-time latent steering; and (4) evaluate playability and conduct a human study. Throughout, we analyse progress with GOCT-style stratified micro-F1 per subdivision (8th/16th/12th/24th/32nd) and the column-exact counter for comparability, a difficulty regressor for conditioning fidelity, a playability suite (jack interval, hand balance, pattern entropy, density variance), and a human A/B against GOCT / AutoOsu / Mapperatorinator. Ablations cover Mel vs MERT features, band width against depth, per-key heads against a joint action token, and the sampling schedule.

## References (selected)

[1] Yi et al. *Beat-Aligned Spectrogram-to-Sequence Generation of Rhythm-Game Charts.* ISMIR 2023.
[2] OliBomby et al. *Mapperatorinator.* github.com/OliBomby/Mapperatorinator.
[3] Lee & Jeong. *AutoOsu.* ISMIR 2023.
[4] Donahue et al. *Dance Dance Convolution.* ICML 2017.
[5] Huang & Yang. *Pop Music Transformer (REMI).* ACM MM 2020.
[6] von Rütte et al. *FIGARO: Fine-Grained Artistic Control (REMI+).* ICLR 2022.

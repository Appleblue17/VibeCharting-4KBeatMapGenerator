<!--
--- Guideline ---
Submit a proposal as a one-page pdf. Provide an outline of your plan for the project and questions you will
investigate / analysis you’ll conduct in the course of it. It may help to define a set of hypotheses you will
test. An integral aspect of the proposal is to define a project idea that is both realistic and ambitious in
scope. Its content can be considered as an extended version of the abstract with more details of
introduction, research goals, research methods, research contributions, and expected research outcomes.
We recommend that you use the project proposal stage to get feedback from the teaching staff on the
project’s feasibility and whether the proposal satisfies the project expectations of the class.

Format: Use the NeurIPS formatting. This markdown file is a draft of the proposal and should be later rewritten in LaTeX.
-->


## VibeCharting: A 4K Beat Map Generator

### Introduction

Rhythm games are a popular genre of video games that challenge players to interact with music through precise timing input.With the advancement of generative AI models, it has been of growing interest to study the automatic generation or design of the sequences of notes, known as beatmaps or charts, that players interact with.

However, designing beatmaps is never a trivial task, as it requires both aesthetic and musical sensibilities and an deep understanding of the game mechanics. In this project, we will focus on one of the most simple yet popular rhythm games, 4K vertically scrolling rhythm games, which only involve four tracks and two types of notes (tap and hold).

The research question we will investigate is: Can we generate high-quality 4K beatmaps that are playable, consistent, and expressive of the music using generative AI models?

We will call a beatmap "playable" if it satisfies the following criteria:

(1) The onset of notes is aligned with the beats of the music, and
(2) The beatmap does not contain any impossible patterns that cannot be played by a human player (e.g., two notes on the same track that are too close together), and
(3) The beatmap does not contain random or chaotic patterns, and the pressure on four tracks should be balanced.

A beatmap is "consistent" if it satisfies the following criteria:
(1) The beatmap is consistent with the musical structure of the song, meaning that it reflects the rhythm, melody, and dynamics of the music, and
(2) The difficulty of the beatmap is consistent throughout the song, meaning that it does not show tremendous variation in note density and difficulty that are not justified by the music.

A beatmap is "expressive" if it satisfies the following criteria:
(1) The beatmap is expressive of the music, meaning that it captures the mood, emotion, and style of the song, and
(2) The beatmap is creative and original, meaning that it does not simply copy existing beatmaps or follow generic patterns.

@TODO ...

### Literature Review

There are two main viewpoints to approach the problem of beatmap generation: (1) analogous to image generation, we can treat the beatmap as a 2D image and use diffusion models to generate it, and (2) analogous to natural language translation, we can treat the beatmap as a sequence of notes and use sequence-to-sequence models to generate it.

@TODO Briefly summarize the existing research on beatmap generation. Highlight the gaps or limitations of existing methods, and where our proposed approach fits in and differs from them.

### Research Methods

We will explore the second approach because:
(1) The "2D image" representation has a width of 4 and a height of the length of the song, so its nature is more like a 1D sequence than a 2D image, and
(2) In 4K rhythm games, the notes are mostly affected by the surrounding music and close-by notes, so the sequential nature of the beatmap is more important than its spatial nature.

@TODO Briefly explain the model architecture and training process, no need to go into too much detail

### Future Plan

@TODO Outline the future plan for the project after the fundamental research is done, like: evaluation and comparison with existing methods, style control, and user study.




## 5. Preliminary Results (Feasibility)

The pipeline already trains and decodes end-to-end. A pre-retrain review fixed the causes of an earlier
collapse (lost column identity in the state input, argmax template collapse, a bar-summary encoder bug,
wrong per-bar masks). With the EOS-less schema and sampled decoding, a small debug model reaches
**micro-F1 0.214 vs 0.148** for the previous schema at equal budget, recovers fine subdivisions (16th F1 0.12), and gives a **monotone** difficulty sweep (440→3,503 events/chart from difficulty 1→7). A
20,000-step full-corpus run is in progress; the remaining gap is row/16th recall (~66% of reference rows), in the decode loop rather than the schema.

## 6. Evaluation Plan

**GOCT-style stratified micro-F1** per subdivision (8th/16th/12th/24th/32nd) and the column-exact counter for comparability; a **difficulty regressor** for conditioning fidelity; and a **playability suite** (same-column re-press/jack interval, hand balance, pattern entropy, density variance, hold validity).
Since charting is one-to-many and aesthetic, we add a **human A/B** against GOCT/AutoOsu/Mapperatorinator and a small user study. Ablations: Mel vs MERT vs fusion; band×depth; per-key heads vs a joint action token; sampling schedule.
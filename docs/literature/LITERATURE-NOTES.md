# LITERATURE NOTES

> 文献速读笔记：每篇给出「要点 / 与我们的关系」。
> Quick reading notes. Each entry = what it is + why it matters for a 4K mania chart generator.
> Status: draft. Links are arXiv / official pages. ★ = direct predecessor / must-read.

Scope: generating a 4-key osu!mania chart from audio, with timing (BPM/offset/meter/sections)
provided as input. Related areas: rhythm-game chart generation, symbolic music representation
and generation, audio front-ends / transcription, and the transformer backbones underneath.

---

## A. Rhythm-game chart generation (most relevant)

### ★ A1. Beat-Aligned Spectrogram-to-Sequence Generation of Rhythm-Game Charts ("GOCT")
- Jayeon Yi, Sungho Lee, Kyogu Lee. ISMIR 2023 Late-Breaking Demo. arXiv:2311.13687.
  Code/demo: https://stet-stet.github.io/goct
- **Closest existing work to our project.** osu!mania **4K**, 14,648 charts / 3,166 songs
  (filtered to 6,781 charts / 2,004 songs for 4K, no off-beat tempo changes, <25 events/beat).
- Recasts charting as **conditional sequence generation** (vs frame-wise binary classification),
  removing the class-imbalance problem.
- Audio: mono **log-Mel, 80 bins, FFT/window 512, hop = 1/48 of a beat** (!!) — the same 1/48
  grid we converged on. Training samples are **beat-aligned 4-beat chunks**.
- Tokens: per event, a **time token (0–95)** + an **action token (97–176, 80 actions)**; EOS padding.
  Two beats of chart tokens are given, the next two are generated, then the window slides.
- Model: **encoder–decoder Transformer, 3 layers, d=256**; difficulty embedding (48-dim).
  Larger models did **not** help. Pretraining on osu!mania then finetuning to Fraxtil/ITG helped.
- Results: micro-F1 **84.6%** on osu!mania. Ablation is the key evidence for us:
  beat-aligned ≫ unaligned, and especially on triplets/24ths:
  12th: 9.2 → **59.2**, 24th: 3.94 → **26.3**, 16th: 47.6 → 64.0.
- Limitations they report: fails on **very sparse low-difficulty** charts; only 4/4 with no
  off-beat tempo changes; unaligned model drifts over time.
- **Takeaway for us:** validates beat alignment + a 1/48 beat grid + time/action tokens. Our
  novelty/differentiation must go beyond this (hierarchical position tokens, better audio
  encoder, explicit handling of sparse difficulties, section/tempo changes, sharper evaluation).

### A2. AutoOsu: Audio-Aware Action Generation for Rhythm Games
- Sihun Lee, Dasaem Jeong. ISMIR 2023 Late-Breaking Demo. https://issyun.github.io/autoosu/
- **CRNN** in a "music translation" style for **osu!mania**; trained on **1,126** public beatmaps.
- Inference requires audio + **tempo + offset + target star rating**; outputs a playable `.osz`.
- Supports only **4/4 and constant tempo**. Reports note-density inconsistency dominated by the
  first seconds of audio.
- **Takeaway:** an independent 4K mania baseline; confirms that **tempo/offset/difficulty as
  inputs** is the practical interface (matches our plan), and that density control is a known
  weak spot to fix.

### A3. Dance Dance Convolution (DDC)
- Chris Donahue, Zachary C. Lipton, Julian McAuley. ICML 2017. arXiv:1703.06891.
- DDR. Founded the **two-stage (bipartite) pipeline**: (1) CNN predicts step **placement**
  from log-Mel frames; (2) LSTM predicts step **selection** (which arrows) over the placed times.
- Uses mirror augmentation (×4) and remains a strong baseline on small datasets.
- **Takeaway:** the origin of "placement then selection"; also the source of the mirror
  augmentation used by later work (and of our earlier observation that mirroring is a symmetry
  of the chart space).

### A4. Time-based Chart Partitioning (TCP)
- Jonah Hanzen, Emily Halina, Matthew Guzdial. AIIDE 2025. DOI:10.1609/aiide.v21i1.36808.
- **osu!mania.** Combines **neural onset detection + symbolic beat snapping + a time-partition
  pattern-matching algorithm**.
- Beats **AutoOsu** on **onset precision** and **local pattern coherence**.
- **Takeaway:** reframes the problem as a hybrid neural+symbolic system; supports our instinct
  that symbolic beat snapping is valuable; introduces "time partitioning" as a way to enforce
  local coherence — a cheap alternative to a big autoregressive model.

### A5. ITGPT: A Transformer-Based Architecture for DDR/In The Groove Charts
- Miguel O'Malley. arXiv:2607.14148 (2026). (arXiv ID as listed on the page.)
- DDR/ITG (also **4-panel**). Keeps DDC's bipartite structure but replaces LSTM with transformers.
- **Placement model:** one-shot over the whole song, output = **48 binary slots per beat**
  (same 1/48 subdivision), **hierarchical encoder** (beat → 4-beat bar → 4-bar phrase → 8-bar
  phrase → global), global self-attention, then Conv1D smoothing. **FiLM** conditioning with
  BPM + fine difficulty. **Diagnostic networks** (pretrained to recover BPM/difficulty from
  generated charts) are added to the loss to keep conditioning honest.
- **Selection model:** autoregressive over **256 step classes** (4 arrows × {none, step, hold,
  release}), context = last **500 steps**, cross-attention to audio, **RVQ audio encoding**,
  multi-step prediction heads (ProphetNet-style) + step-history dropout, and an n-gram
  **repetition penalty** at sampling.
- Loss weighting is directly informative for us: downbeat/16th positions weight **2**,
  **triplet/24th positions weight 1.5**, others **0.5** (class imbalance).
- **Takeaway:** a modern, strong blueprint for exactly our problem shape — one-shot 1/48
  placement + autoregressive selection, hierarchical audio encoder, conditioning diagnostics,
  explicit triplet weighting. Also confirms mirror augmentation and beat/BPM from the editor
  algorithm (ArrowVortex).

### A6. TaikoNation: Patterning-Focused Chart Generation for Rhythm Action Games
- Emily Halina, Matthew Guzdial. FDG 2021.
- **Taiko no Tatsujin.** Focuses on **patterning** rather than isolated onset placement.
- **Takeaway:** pattern-centric generation improves perceived quality; motivates explicitly
  modeling local patterns (e.g., our "compound row tokens" / refinement ideas).

### A7. GenéLive! Generating Rhythm Actions in Love Live!
- Takada et al. AAAI 2023.
- Rhythm-game action generation; shows that **tempo conditioning** helps against temporal
  sparsity / class imbalance.
- **Takeaway:** more evidence that injecting musical/tempo structure beats pure frame-wise ML.

### A8. Mapperatorinator
- OliBomby. GitHub: https://github.com/OliBomby/Mapperatorinator
- Multi-gamemode osu! generator. **Mel spectrogram → sparse event tokens**, built on a modified
  **Whisper encoder–decoder** (~219M). Mel: 16 kHz, 128 bins, `n_fft=1024`, hop 128 (8 ms),
  encoder `conv2` stride 2 → effective ~16 ms tokens.
- Mania representation: `TIME_SHIFT` (10 ms monotonic), `MANIA_COLUMN`, `HOLD_NOTE`/`HOLD_NOTE_END`;
  metadata prefix tokens (gamemode, difficulty, mapper, year, keycount, descriptors); CFG.
- Long generation: overlapping windows + decoder pre-fill + monotonic-time logit processor;
  V29+ adds a **diffusion** coordinate refiner.
- **Takeaway:** our reference baseline to beat. Its weaknesses (flat 10 ms stream, implicit
  musical structure, dense audio contexts, AR seam machinery) are exactly what we target.

### A9. osu-diffusion
- OliBomby, NiceAesth. GitHub: https://github.com/OliBomby/osu-diffusion
- **Diffusion** over osu!standard coordinates (a different generation paradigm from AR tokens).
- **Takeaway:** the alternative paradigm; Mapperatorinator reuses it only to refine coordinates.
  Worth remembering if we ever want a non-autoregressive/diffusion decoder.

---

## B. Symbolic music representation & generation

### ★ B1. Pop Music Transformer: Beat-based Modeling and Generation (REMI)
- Yu-Siang Huang, Yi-Hsuan Yang. ACM MM 2020. arXiv:2002.00212. Code: https://github.com/YatingMusic/remi
- **The paper in `refs/`.** Introduces **REMI** (Revamped MIDI-derived Events): the sequence is
  built from **`Bar` + `Position`** tokens (position within a bar, quantized to **Q=16** in the
  4/4 experiments), plus **`Tempo`** (per beat) and **`Chord`** tokens, and note events encoded as
  `Note Velocity` → `Note On` → **`Note Duration`** (no Note-Off, no `Time-Shift` deltas).
- Motivation: the standard MIDI-like representation (Performance RNN) uses relative `Time-Shift`,
  which causes **cumulative timing drift** and unstable beats. `Bar`+`Position` give an explicit
  **metrical grid**, so the model "counts beats" and no longer drifts.
- Model: **Transformer-XL**, 12 layers, 8 heads, ~41M params, 775 pop-piano pieces. Evaluated with
  objective **beat/downbeat STD + downbeat salience** and a listening test: REMI beats Music
  Transformer, and removing `Tempo` hurts expressive rhythm.
- **Key limitation for us:** Q=16 cannot represent **triplets**; they tried finer grids
  (32nd/64th) to include triplets/swing and it **fragmented** badly — "beyond the capability of
  Transformer-XL". Only 4/4, one dataset.
- **Takeaway:** our chosen representation (absolute `Bar`/`Position` + musical position embedding)
  *is* REMI. Our improvement over it: a **1/48 grid** (or hierarchical position) so triplets are
  representable, and a stronger audio-conditioned architecture than Transformer-XL.

### B2. Music Transformer: Generating Music with Long-Term Structure
- Cheng-Zhi A. Huang et al. ICLR 2019. arXiv:1809.04281.
- **Relative attention**; extends coherent generation to ~1 minute of classical piano.
- **Takeaway:** the standard symbolic-music backbone and the baseline REMI improves upon.

### B3. Compound Word Transformer: Full-Song Music over Dynamic Directed Hypergraphs
- Wen-Yi Hsiao et al. AAAI 2021. arXiv:2101.02402.
- Packs each note (or simultaneous note set) into a **compound "word" token**; models sequences of
  compound words. Faster and better than note-by-note decoding.
- **Takeaway:** strong support for our "one compound token per time-row / chord" idea — shorter
  sequences, chord structure explicit.

### B4. Museformer: Fine- and Coarse-Grained Attention for Music Generation
- Yu et al. 2022. arXiv:2210.10349.
- **OctupleMIDI** compound tokens (8 fields per note) + an attention scheme that mixes local
  structural windows with global attention → long songs efficiently.
- **Takeaway:** compound tokens + efficient long-context attention are a proven combination;
  relevant to our windowing/context-length problem.

### B5. Anticipatory Music Transformer
- John Thickstun, David Hall, Chris Donahue, Percy Liang. TMLR 2024 (arXiv 2023).
  https://arxiv.org/abs/2306.08620
- Controllable **infilling/anticipation**: conditions on both past and future context, useful for
  accompaniment and edits.
- **Takeaway:** inspiration for non-causal conditioning and for "generate a section given what
  comes before and after" (relevant to seams and to `add_to_beatmap`-style editing).

### B6. A Hierarchical Latent Vector Model for Learning Long-Term Structure in Music (MusicVAE)
- Adam Roberts et al. ICML 2018. arXiv:1803.05428.
- Hierarchical seq2seq **VAE**; a latent "plan" captures long-term structure, decodes to a short
  performance; latent interpolation/attribute control.
- **Takeaway:** the clean answer if we later want **style/diversity control**; complements (does
  not replace) an autoregressive decoder.

### B7. This Time with Feeling: Learning Expressive Musical Performance (Performance RNN)
- Sageev Oore et al. 2018. arXiv:1808.03715.
- The canonical **MIDI-like** representation: `Note-On`/`Note-Off` + relative **`Time-Shift`**,
  with velocity; expressive timing/dynamics.
- **Takeaway:** the baseline that REMI argues against; useful to understand the design space.

### B8. LakhNES: Cross-Domain Pre-Training for Multi-Instrumental Music Generation
- Chris Donahue et al. ISMIR 2019. arXiv:1907.04868.
- Pretraining on a large cross-domain corpus improves downstream multi-instrument generation.
- **Takeaway:** pretraining helps; echoes GOCT's "pretrain on osu!mania then finetune".

### B9. MusicBERT: Symbolic Music Understanding with Large-Scale Pre-Training
- Mingliang Zeng et al. ACL Findings 2021.
- OctupleMIDI-based **masked-token / bar-level** pretraining for symbolic music.
- **Takeaway:** a recipe for pretraining on unlabeled/abundant symbolic data (and for chart-style
  representation learning).

### B10. Symbolic Music Generation with Diffusion Models
- Gautam Mittal et al. 2021. arXiv:2103.16091.
- Applies **diffusion** to symbolic music (piano rolls), with inpainting/editing as natural ops.
- **Takeaway:** the diffusion option for the decoder if we revisit non-autoregressive generation.

### ★ B11. FIGARO: Generating Symbolic Music with Fine-Grained Artistic Control (REMI+)
- Dimitri von Rütte, Luca Biggio, Yannic Kilcher, Thomas Hofmann. ICLR 2022. arXiv:2201.10936.
- Introduces **REMI+**: extends REMI to **multi-track** and **multi-time-signature** sequences by
  adding `Program` and `TimeSignature` tokens. **This is the main prior art for meter changes.**
- Uses a **description-conditioned** VAE to control attributes (explicit + learned representations)
  — relevant to our style-control goal.
- **Takeaway (important for us):** the closest precedent for our "musical position to support
  tempo/meter change" idea. It shows the representation is workable — but it lives in *symbolic*
  music (clean MIDI), not audio-conditioned charting.

### B12. PerTok (Performance Tokenizer) — MidiTok
- Lemonaide. Documented in MidiTok: https://miditok.readthedocs.io/en/v3.0.5/tokenizations.html
- Designed explicitly to capture the **full spectrum of rhythmic values — 16ths, 32nds, and
  various denominations of triplets** — while minimizing vocabulary size and sequence length.
- Uses **multiple overlapping `beat_res` values** plus optional **MicroTiming** tokens; `Bar`
  tokens reduce sequence length and **timing drift**.
- **Takeaway:** the most triplet-aware tokenization we found; a concrete reference for our
  subdivision handling. Also a reminder that **MidiTok** is a mature toolkit (REMI / REMI+ / TSD /
  CPWord / Octuple / PerTok) we can reuse or imitate rather than hand-rolling everything.

### B13. Composer Vector: Style-Steering Symbolic Music Generation in a Latent Space
- Xunyi Jiang, Mingyang Yao, Jingyue Huang, Julian McAuley. arXiv:2604.03333.
- **Inference-time latent steering**, no retraining: compute a **mean hidden-state vector** per
  style (composer) by averaging activations at a probe-selected layer over a corpus, then inject
  `h ← h + α·s_c` (norm-preserving) into the residual stream during generation.
- Gives continuous **intensity** control via `α`, **style fusion** (linear combination of vectors),
  **style suppression** (negative weights), and a **format-preservation rule** (do not steer
  structural tokens such as bar lines).
- **Takeaway:** a cheap, elegant mechanism for our style/skillset control — composes with an AR
  decoder, no architecture change. The format-preservation trick maps directly onto "never let
  style steering corrupt timing/structure tokens".

### B14. Dance Dance Gradation (DDG)
- Yudai Tsujino, Ryosuke Yamanishi. ICEC 2018. DOI:10.1007/978-3-319-99426-0_15.
- Dedicated **difficulty-adjustment** system: learns the relationship between hard and easy charts
  and can synthesize **intermediate difficulty levels** between two trained levels.
- **Takeaway:** the clearest prior work treating **difficulty as a first-class control axis**;
  evidence that difficulty conditioning is not solved by a scalar embedding alone.

---

## C. Audio front-end, transcription, and MIR building blocks

### C1. Onsets and Frames: Dual-Objective Piano Transcription
- Curtis Hawthorne et al. ISMIR 2018. https://research.google/pubs/onsets-and-frames-dual-objective-piano-transcription/
- **Two heads**: an **onset** head (note starts) + a **frame** head (note active), combined; the
  standard formulation for piano transcription.
- **Takeaway:** the source of our "onset + sustain" two-head idea; also the tool that produced the
  MIDI training data for Pop Music Transformer.

### C2. MT3: Multi-Task Multitrack Music Transcription
- Josh Gardner et al. ICLR 2022. arXiv:2111.03017.
- Token-based (T5) seq2seq transcription across instruments/datasets; strong transfer.
- **Takeaway:** audio→symbolic-as-tokens works well and transfers; token vocabulary design matters.

### C3. wav2vec 2.0
- Alexei Baevski et al. NeurIPS 2020. arXiv:2006.11477.
- **Convolutional feature encoder** (7 blocks, total stride 320 on 16 kHz → **50 Hz**) followed by a
  transformer; self-supervised.
- **Takeaway:** the reference design for our **multi-rate / hierarchical conv stem** — learn local
  features at high resolution, then shrink the sequence for the transformer.

### C4. MERT: Acoustic Music Understanding Model with Large-Scale Self-Supervised Training
- Yizhi Li et al. ICLR 2024. arXiv:2306.00107.
- Self-supervised **music** encoder (teacher distillation + multi-task) that yields strong general
  music features.
- **Takeaway:** candidate replacement/addition for a hand-crafted Mel front-end; may improve
  onset/beat-sensitive features and reduce training cost. Worth an ablation.

### C5. Beat This! Accurate Beat Tracking without DBN Postprocessing
- Francesco Foscarin et al. ISMIR 2024.
- Modern beat/downbeat estimation without a DBN post-processor.
- **Takeaway:** our plan takes timing as **input**, so we don't need this at inference — but it is
  the natural **fallback** for songs without timing, and a useful feature extractor for ablations.

### C6. Joint Beat and Downbeat Tracking with Recurrent Neural Networks
- Sebastian Böck, Florian Krebs, Gerhard Widmer. ISMIR 2016. (madmom library.)
- The RNN+DBN model used by REMI to obtain `Bar`/`Tempo` labels.
- **Takeaway:** historical context for how beat/downbeat structure is obtained; also shows the
  classical approach's limits (which is why we take timing as input instead).

---

## D. Backbones / background

### D1. Attention Is All You Need — Vaswani et al. 2017. arXiv:1706.03762. The base transformer.
### D2. Transformer-XL — Dai et al. ACL 2019. arXiv:1901.02860. Segment-level recurrence; REMI's backbone.
### D3. Whisper — Radford et al. 2022. arXiv:2212.04356. Speech encoder–decoder; Mapperatorinator's backbone and a convenient template for "audio → token sequence".

---

## Quick adjacency map

```
frame-classification:  DDC ──▶ AutoOsu, GenéLive!
two-stage placement:   DDC ──▶ DDCL ──▶ ITGPT        (DDR/ITG)
sequence generation:   Music Transformer ──▶ Pop Music Transformer (REMI)
                       └──▶ Compound Word / Museformer (compound tokens, long context)
                       └──▶ GOCT ──▶ (our project)    (osu!mania 4K)
musical position:      REMI ──▶ REMI+/FIGARO (multi-meter) ──▶ PerTok (triplet/microtiming)
neural + symbolic:     TCP, TaikoNation
difficulty:            DDC subsets ──▶ DDG (fine-tuning levels) ──▶ ITGPT diagnostics
style control:         MusicVAE / style-VAE ──▶ FIGARO ──▶ Composer Vector (latent steering)
diffusion:             osu-diffusion, Mittal et al.
audio front-end:       Performance RNN ──▶ Onsets&Frames ──▶ MT3; wav2vec2 / MERT
backbone:              Transformer ──▶ Transformer-XL / Whisper ──▶ Mapperatorinator
```

## Local artifacts

- `refs/` — 24 paper PDFs (see filenames; one per entry above).
- `external/` — cloned repositories: `goct_ismir2023` (code + splits + DDC baselines),
  `AutoOsu` (code + checkpoints), `remi`, `compound-word-transformer`, `osu-diffusion`,
  `MusicTransformer-pytorch`.

# LITERATURE REVIEW (DRAFT)

> 文献综述草稿 — 用于把已有工作映射到我们的设计决策，并明确可改进的空白点。
> Draft, not final. Companion to `LITERATURE-NOTES.md` (per-paper notes).
> Scope: generate a **4-key osu!mania chart** from audio, given timing as input
> (BPM / offset / meter / sections). Goal: match or beat Mapperatorinator on playability,
> build a usable tool, limited compute, novelty not required.

---

## 1. Task definition (as we settled it)

- **Input:** audio (Mel / learned features) + **timing structure** (BPM, offset, meter, section
  boundaries) + conditioning (difficulty, style indicators such as density / jack / stream / tech).
- **Output:** a 4-column chart on a **musical grid** (not raw 10 ms time), as an ordered sequence of
  musical-position events or a 4×T grid.
- **Key constraint we adopted:** timing is supplied at both train and test time, so we never need to
  detect song structure (removes the biggest detection-error risk; matches AutoOsu's interface and
  Mapperatorinator's `in_context=[TIMING]`).

---

## 2. Taxonomy of prior approaches

There are four recurring paradigms in rhythm-game charting:

| Paradigm | Examples | Idea | Weakness |
|---|---|---|---|
| **Frame classification** | DDC placement CNN, AutoOsu, GenéLive!, TaikoNation | predict a binary event per audio frame | severe class imbalance; poor timing coherence; density drift |
| **Sequence generation (seq2seq/AR)** | GOCT, Mapperatorinator, REMI-style | predict a token sequence of events | must decide timing; drift unless beat-aligned |
| **Bipartite / two-stage** | DDC, DDCL, ITGPT | (1) **placement** = where events are (often one-shot); (2) **selection** = which keys/pattern (often AR) | two models; selection limited by placement errors |
| **Diffusion / non-AR dense** | osu-diffusion, Mittal et al. | denoise a piano-roll / coordinates | slow; long-form coherence; less mature for charts |

**Our leaning (from earlier discussion):** **sequence generation** over musical-position tokens, with
the option to adopt the **bipartite** split if pattern quality demands it. Pure one-shot dense
non-AR is risky because charting is one-to-many (mirror symmetry, pattern choice).

---

## 3. What the literature says on each design axis

### 3.1 Output representation — the most decision-relevant axis

- **MIDI-like** (`Time-Shift` + `Note-On/Off`): relative time causes **cumulative drift**; used by
  Performance RNN and DDC. **REMI** was invented to fix this.
- **REMI** (`Bar` + `Position` + `Tempo` + `Chord` + `Note Duration`): explicit **metrical grid**,
  no drift; empirically better beat regularity and preferred in listening tests. BUT its `Position`
  grid is **Q = 16** in 4/4 → **cannot represent triplets**; the authors report that going finer
  (32nd/64th) **fragmented** badly with Transformer-XL and they abandoned it. Only 4/4.
- **GOCT (osu!mania 4K)** resolves the triplet issue by using **hop = 1/48 of a beat** and encoding
  each event as a **time token (0–95 for 2 beats) + action token (80 actions)**; beat-aligned
  training is shown to be **essential** (12th F1 9.2 → 59.2 after alignment). This is the closest
  and most important precedent.
- **ITGPT** independently lands on **48 slots per beat** for the placement output, and a
  **256-class compound "step" token** (4 arrows × {none, step, hold, release}) for selection.
- **Compound tokens** (Compound Word Transformer; Museformer's OctupleMIDI) shorten sequences by
  packing a whole note/chord into one token — directly analogous to our "one row/chord token per
  grid cell".

**Conclusions for us:**
1. Use a **musical, absolute-position representation**, not raw ms. We already chose this.
2. The grid must cover **duple *and* triple** subdivisions → **1/48 of a beat** (LCM(16,12)) is the
   natural common resolution. This is now validated by two independent works (GOCT, ITGPT).
3. Prefer a **compact per-row / per-chord token** over one token per note to keep sequences short.
4. Consider **hierarchical position** (`Bar`, `beat`, `subdivision denominator`, `offset`) so the
   representation degrades gracefully and can represent mixed subdivisions without a 48-way softmax.

### 3.2 Audio front-end

- Standard: **log-Mel** (80 bins typical; DDC uses 3 STFT window sizes 23/46/92 ms; Mapperatorinator
  uses 128 bins at 16 kHz, hop 128). GOCT: 80 bins, window 512, **hop = 1/48 beat**, beat-aligned.
- **Beyond Mel:** wav2vec 2.0's **hierarchical conv stem** (16 kHz → 50 Hz) is the template for
  "high local resolution, low transformer rate". **MERT** offers self-supervised *music* features
  that may capture onsets/timbre better than hand-made Mel.
- **Our plan:** beat-aligned log-Mel + a **multi-rate conv stem**; run an ablation with **MERT** (or
  Mel+MERT fusion) to see whether it helps onset/beat precision and reduces training cost.

### 3.3 Decoder paradigm

- **GOCT**: encoder–decoder Transformer, **3 layers, d=256**, 4 beats of audio in → 2 beats of
  tokens out, sliding autoregressively. Small model sufficed; bigger did not help.
- **Mapperatorinator**: Whisper encoder–decoder, sparse event tokens, ~219M, windows + prefill.
- **ITGPT**: bipartite; placement is **one-shot** over the whole song (fast: ~0.06 s), selection is
  **AR over 500-step context** with cross-attention to audio.
- **DDC/DDCL**: placement CNN/ConvLSTM then selection LSTM; the basis of the bipartite family.

**Conclusions for us:** an **AR decoder over musical-grid events** is well-supported and matches our
preference. If local pattern quality is weak, the **bipartite split** (one-shot placement on the
1/48 grid + AR selection of column/pattern) is the most promising alternative — it separates the
easy, high-recall "where" from the harder, style-dependent "which columns".

### 3.4 Conditioning

- **Difficulty** is universal: osu star rating, DDR/ITG integer level, difficulty buckets.
- **BPM / offset / tempo** are given in practice: AutoOsu requires them; ITGPT uses the editor's
  (ArrowVortex) BPM algorithm; DDCL uses Δ-beat sampling; GOCT beat-aligns. We provide sections.
- **Style**: Mapperatorinator conditions on mapper ID + descriptors + CFG. **No prior work we found
  exposes explicit skillset controls** (density / jack / stream / tech) — this is a genuine opening.
- **ITGPT's diagnostic networks** (predict BPM and difficulty *back* from the generated chart, add
  to the loss) are a neat way to keep conditioning faithful — worth borrowing, and usable as an
  evaluation metric ("does difficulty X actually produce a chart of difficulty X?").

### 3.5 Long-form generation

- Mapperatorinator: overlapping windows + decoder pre-fill + monotonic time constraint.
- REMI: Transformer-XL segment recurrence. Museformer: fine/coarse attention for long songs.
- GOCT: beat-aligned sliding window. ITGPT: whole-song one-shot placement + bounded AR selection.
- **Our plan (revised):** **no sliding window and no decoder pre-fill.** Encode the whole song once
  and run a single continuous causal decoder over the whole chart. Bound the *attention span* (local
  band), not the *sequence*; long-range state is carried by per-bar summary tokens. See §5b and
  `ARCHITECTURE.md` §6.

### 3.6 Evaluation

- **GOCT**: micro-F1 over event time positions, **stratified by subdivision** (8th/16th/12th/24th/
  32nd). This is the most relevant protocol — adopt it. Note their 24th-note F1 is only **26.3%**.
- **REMI**: beat/downbeat STD + downbeat salience (audio-based rhythm quality).
- **TCP**: onset precision and local pattern coherence.
- **Mapperatorinator**: FID + trained classifier.
- **Human/playability**: still the gold standard; charting is aesthetic and one-to-many, so
  per-cell F1 alone is insufficient. We should define a playability-oriented evaluation early.

---

## 4. Gaps and where our project can add value

1. **Triplets / mixed subdivisions remain weak.** REMI cannot represent them; GOCT/ITGPT add them
   but accuracy on 24th notes is low (~26%). A **hierarchical position tokenization** (or better
   sub-division handling) is a concrete, defensible improvement.
2. **Sparse / low-difficulty charts fail.** GOCT reports catastrophic failure on sparse charts;
   AutoOsu reports density drift. A **difficulty/density conditioning with a diagnostic loss** is a
   promising fix.
3. **Timing/meter/tempo changes are out of scope in prior work** (REMI and GOCT: 4/4 only; AutoOsu:
   constant tempo). Taking **sections as input** lets us support these directly.
4. **No explicit style/skillset control.** Density / jack / stream / tech conditioning is unexplored
   and could be a differentiator (and can be labeled for free via osu's difficulty/skillset tooling).
5. **Audio front-end is uniform (Mel).** Learned music features (MERT) and multi-rate conv stems are
   underexplored for charting; a plausible accuracy/efficiency win.
6. **Local pattern coherence** is called out by TCP and TaikoNation and attacked with penalties
   (ITGPT repetition penalty) and pattern matching. Explicit pattern modeling may matter as much as
   raw onset F1.
7. **No standard playability metric.** F1 does not measure whether a chart is fun/playable; a
   metric/classifier for playability would itself be a contribution.

---

## 5. Tentative design sketch (to be refined)

```
audio ──▶ beat-aligned log-Mel ──▶ multi-rate conv stem ──▶ Transformer encoder ──▶ memory
                                                                                      │
timing (BPM/offset/meter/sections) ──┐                                               │
conditioning (difficulty, style) ────┴──▶ conditioning tokens / FiLM ────────────────┤
                                                                                      ▼
         decoder over absolute musical positions on a 1/48 grid (Bar / beat / offset)
                                                                                      │
                    per position: columns × { onset, sustain }  (or compound token)
                                                                                      ▼
                            post-process: hold pairing, validity, density check
```

- **Representation:** absolute musical position; 1/48 base resolution; compact per-row/chord output.
- **Decoder:** autoregressive (our preference), with the bipartite (placement → selection) variant as
  a fallback if local pattern quality is insufficient.
- **Conditioning:** difficulty (star rating), BPM/offset/meter/sections, and style knobs
  (density / jack / stream / tech) — the last being our differentiator; add ITGPT-style **diagnostic
  auxiliary losses** to keep conditioning faithful.
- **Front-end:** multi-rate conv stem on Mel; ablate MERT.
- **Evaluation:** GOCT-style stratified micro-F1 + a playability/difficulty diagnostic + human eval.

---

## 5b. Context design — GOCT vs ITGPT (verified from code)

Measured from the actual sources (`goct_ismir2023/code/model/gorstconditionininputtiming.py`,
`conf/model/mel.yaml`; ITGPT paper §5).

| | Audio context | Output memory | Depth / width | Timing prediction |
|---|---|---|---|---|
| **GOCT** | **4 beats** (encoder positional embedding `4*48=192`; inference slices 192 frames) ≈ **1.3–2.0 s** | bounded decoder prefix (`decoder_max_length=200`) | **3 enc + 3 dec**, hidden **256**, 8 heads | predicts time token + action token |
| **ITGPT placement** | **whole song / ≤2000 beats**, hierarchical: beat → 4-beat bar → 4-bar phrase → 8-bar phrase → 64-beat → **global self-attention** | one-shot over the song | d_model **256** | 48 binary slots per beat (one-shot) |
| **ITGPT selection** | ±10 frames (~**200 ms**) around each placed step, cross-attended | **last 500 steps** (~1 min of chart) | d_model **256** | autoregressive over 256 step classes |
| **Mapperatorinator** | ~**16 s** window, 90% overlap + prefilled decoder | 50% decoder pre-fill | ~219M (Whisper) | sparse 10 ms TIME_SHIFT |

**Key finding: GOCT is a very *local* model** (~1.5 s of audio, no song-level state). It cannot
learn phrase or section structure. ITGPT's **hierarchical encoder** is the blueprint for very
long-range context.

**Revised decision (design round).** Rather than Mapperatorinator's overlapping window + decoder
pre-fill, we **encode the whole song once and generate the whole chart in a single causal pass**. The
sequence is unbounded; what is bounded is the **attention span** — each row attends to a local band
of recent rows plus **per-bar summary tokens** (the `BAR` hidden states). This removes generation
boundaries, overlap recomputation, and pre-fill exposure bias at a cost that is ~linear in song
length. Rationale, measurements and the rejected alternative: `DEVELOPMENT-LOG.md`; architecture:
`ARCHITECTURE.md` §5–§6.

**Vocabulary reference (GOCT, 178 tokens):** time tokens `0–95` (2 beats at 1/48), `96` = beat,
`97–176` = chart tokens (80 combinations: each of 4 keys ∈ {0,1,2} in base 3, excluding all-zero),
`177` = bar/EOS.

---

## 5c. Benchmarking: what the metrics actually are

### GOCT's metric (verified in `code/counter/osu4kcounter.py`)
- A **2-beat window = 96 slots** at 1/48-beat resolution. A *chart token* encodes the four keys'
  states as a base-3 number (each key ∈ {0, 1, 2}) → 3⁴−1 = **80 combinations**.
- The evaluator builds a 96-length board for reference and prediction, aggregates
  **TP / FP / FN over all slots and all songs**, and reports **micro** precision / recall / F1.
- Three counters:
  - `Osu4kTwoBeatTimingCounter` — is *an* event present in this slot (ignores which keys)?
  - `Osu4kTwoBeatOnsetCounter` — same, computed via chart tokens.
  - `Osu4kTwoBeatNotesCounter` — compares **each key separately** (column-exact).
- **Stratification by subdivision** is the important part. A beat = 48 slots, so the offset class is
  determined by which subdivisions a slot is a multiple of:

  | Subdivision | Beat = 48 slots | Slot spacing |
  |---|---|---|
  | quarter | 48 | 48 |
  | 8th | 24 | 24 |
  | 16th | 12 | 12 |
  | **12th (triplet)** | 16 | 16 |
  | 32nd | 6 | 6 |
  | **24th** | 8 | 8 |

  F1 is reported **per subdivision group**. **"24th-note F1" = micro-F1 restricted to events lying
  on a 1/24-beat offset** — i.e. how well sextuplet-level subdivisions are recovered.
  GOCT: **26.3%** (aligned) vs 3.94% (unaligned). Dataset frequencies: 8th 31.3%, 16th 20.7%,
  12th 3.1%, 32nd 1.8%, 24th 1.3%.
- **Tolerance:** the unaligned baseline counts a prediction correct if within **30 ms** of any
  ground-truth time token; the aligned model is matched exactly on the grid.

### Other metrics in the literature
- **ITGPT:** placement precision / recall / F1 and PR-AUC; selection accuracy over 256 classes;
  generation time; difficulty/BPM **diagnostic** error.
- **REMI:** beat STD, downbeat STD, downbeat salience (audio analysis of generated music) + listening
  tests.
- **Mapperatorinator:** **FID** between generated and real beatmap feature distributions + a trained
  classifier.
- **TCP:** onset precision + local pattern coherence.

### Why F1 alone is insufficient (and what our suite should add)
1. F1 says nothing about **playability** (jacks, hand balance, technical patterns).
2. F1 says nothing about **difficulty fidelity** (is the requested star rating achieved?).
3. The task is **multimodal** — a valid chart can score poorly against a single reference
   (mirror symmetry is the extreme case).
4. It ignores **column assignment** unless the per-key counter is used.
5. Nothing captures **aesthetics**.

**Proposed suite:** GOCT-style stratified timing F1 (for comparability) + the column-exact counter +
a **difficulty regressor** (ITGPT-style) for fidelity + a **style classifier** for the intended
skillset + playability heuristics / a learned playability model + human A/B against
GOCT / AutoOsu / Mapperatorinator.

---

## 6. Open questions

1. **AR sequence vs bipartite placement+selection** — which gives better pattern quality per unit
   compute? ITGPT suggests the bipartite split is strong and cheap; GOCT suggests plain seq2seq
   scales with data.
2. **Per-row multi-label (onset/sustain) vs compound action token (à la ITGPT's 256 classes)** —
   the former is more flexible (arbitrary chords), the latter is compact and proven.
3. **Mel vs MERT vs both** — accuracy vs cost; needs an ablation.
4. **Hierarchical position vs flat 1/48** — compactness vs representational simplicity.
5. **Style indicators** — exact definition, labeling source (rosu-pp skillsets?), and how to
   condition without hurting onset accuracy.
6. **Sparse low-difficulty charts** — the shared failure mode; needs a deliberate treatment.
7. **Playability evaluation** — what to measure and how.
8. **Context mechanics** — *decided:* whole-song, no sliding window/pre-fill; a bounded attention
   span (local band + per-bar summaries). Remaining sub-items: band width `B` vs depth, encoder
   memory rate, and whether bar summaries need a phrase level (see §5b and `ARCHITECTURE.md` §6).
9. **How far to go on musical structure** — meter/tempo change is attempted (REMI+) but fragile;
   polyrhythm is essentially unaddressed anywhere.

---

## 6b. Our positioning (early-stage plan)

Reference implementation to start from: **GOCT** (closest, has code + splits), with three deliberate
departures:

1. **Our audio front-end** — beat-aligned Mel + a multi-rate / hierarchical conv stem (vs GOCT's
   direct 4-beat Mel encoding), enabling longer context.
2. **Longer context — whole-song attention with a bounded span** (local band + per-bar summaries;
   vs GOCT's ~1.5 s / 4 beats), to capture phrase-level patterning without seams or pre-fill.
3. **Musical position representation** — borrowed from symbolic music (REMI / REMI+ / CPWord /
   Octuple / PerTok) to locate notes, so that **tempo change, triplets, and polyrhythm** are
   supported. *The representation is decided in §7 (open sub-items listed in §7.6).*

**Stated innovation claims (to be validated, not assumed):**
- **I1. Musical position representation for charting** — importing a symbolic-music positional
  scheme into audio-conditioned chart generation, with honest support for tempo/meter changes,
  triplets, and (ambitiously) polyrhythm. Prior art exists in symbolic music (REMI+) but not in
  charting from audio.
- **I2. Style control** — explicit, steerable style/skillset conditioning (density, jack, stream,
  tech). Unexplored in chart generation. Candidate mechanisms: conditioning tokens (cf.
  Mapperatorinator), FiLM/AdaLN, and **inference-time latent steering** (Composer Vector) which
  needs no retraining and supports intensity/fusion/suppression.

**Phasing (draft):**
```
Stage 0  Reproduce GOCT (code + splits cloned) as the baseline
Stage 1  Swap in our audio front-end + 8-bar sliding-window context; verify it learns
Stage 2  Musical position representation (tempo/meter change, triplets)
Stage 3  Difficulty fidelity + sparse-chart handling
Stage 4  Style control (conditioning first; latent steering if needed)
Stage 5  Polyrhythm, long-form consistency, playability
```
Style control can be deferred (Stage 4) — but the token/position schema chosen in Stage 2 must
**leave room for it**, so the conditioning interface should be decided early even if implemented later.

---

## 7. Token & position representation (design decision)

> Status: **decided for Stage 1** (design round). Open sub-items are listed in §7.6.
> This section is the authoritative tokenizer spec; `ARCHITECTURE.md` summarizes it.

### 7.1 Timing is given, not inferred

The `.osu` `[TimingPoints]` line is:

    time,beatLength,meter,sampleSet,sampleIndex,volume,uninherited,effects

- `meter` (integer) = **beats per measure** — the time-signature numerator. It is *not* restricted
  to a power of two.
- `beatLength` (uninherited points) = ms per beat → BPM.
- Inherited (green) points ignore `meter`; only uninherited (red) points define BPM/meter sections.

So **BPM, offset and meter changes are known at both training and inference time**; we never infer
them. This removes the main detection risk, settles the concern about placing `bar` correctly, and
resolves the tempo / time-signature-change issue raised in the original brainstorm.

GOCT already implements exactly this parsing and computes per-note `(bar, position-in-bar, beat
phase)`:

- `osu-to-ddc/osutoddc/converter/osuparser.py:82` parses `meter`;
- `osutoddc.py:112` — `now_bar = roundup(previous_bar + (now_beat - previous_beat) / previous_meter)`;
- `osutoddc.py:239` — `current_bar = int(round_to_nearest_48th(current_delta_beat) / current_meter) + current_starting_bar`;
- `osutoddc.py:246` — bar length in 1/48 slots = `current_meter * 48`.

**However, GOCT discards all of it at encode time.** The encoder actually used
(`TwoTwoEncoder.encode`, `code/loader/beatencoder.py:173-185`) emits only `beat_token` + time +
chart tokens; the `bar_token = 177` defined in `code/counter/vocabulary.py` is never emitted. We can
therefore keep GOCT's proven bar arithmetic and *re-introduce* the structure it threw away — a
low-risk, high-value change.

### 7.2 Resolution — two different “1/48”s (corrected)

> **Correction.** An earlier draft said “12 positions per quarter note (= 1/48 of a quarter note) …
> the same base resolution GOCT and ITGPT use”. Both halves were wrong: 12-per-quarter is 1/12 of a
> quarter, and GOCT/ITGPT use a grid **4× finer**. The corrected picture follows.

“1/48” is ambiguous, and the two readings differ by a factor of four:

| Grid | Positions / beat | Positions / 4/4 bar | Positions / 3/4 bar | Used by |
|---|---|---|---|---|
| **1/48 of a beat** | 48 | 192 | 144 | **GOCT** (“hop … 1/48 of a beat”), **ITGPT** (“48 length binary vectors” per beat) |
| **1/48 of a whole note** (= 1/12 beat) | 12 | 48 | 36 | **FIGARO / REMI+** (“12 note onset positions per quarter note”) |

Which note values each grid represents **exactly** (a ✓ means an integer position exists):

| Note value | Length (beats) | 12/beat grid | 48/beat grid |
|---|---|---|---|
| 8th | 1/2 | 6 ✓ | 24 ✓ |
| triplet 8th | 1/3 | 4 ✓ | 16 ✓ |
| 16th | 1/4 | 3 ✓ | 12 ✓ |
| 24th (16th triplet) | 1/6 | 2 ✓ | 8 ✓ |
| **32nd** | 1/8 | **1.5 ✗** | 6 ✓ |
| 64th | 1/16 | 0.75 ✗ | 3 ✓ |
| 128th | 1/32 | 0.375 ✗ | 1.5 ✗ |

**Recommendation: 48 positions per beat (the GOCT/ITGPT grid), i.e. `R = 48`.** Rationale:

- Our emission is **sparse** — one row per occupied position, not one token per grid slot — so grid
  resolution does **not** change sequence length. The only cost is a larger `POS` softmax
  (48 × meter = 192 for 4/4).
- It represents **32nd notes exactly**, which occur often enough in high-difficulty charts to matter.
- It matches GOCT, so a Stage 1 comparison against the baseline is apples-to-apples.
- The audio front-end uses a 1/48-beat hop (as GOCT does), so `POS` and audio frames align 1:1.

**Alternatives.** (i) The FIGARO grid, `R = 12` (48 per 4/4 bar), keeps `POS` small but cannot place
32nds exactly. (ii) Decompose `POS` into `(beat-in-bar, subposition)` heads, keeping each softmax
small while retaining 48/beat precision.

> **Status: confirmed.** `R = 48` positions per beat (the GOCT/ITGPT grid). The rest of this
> section is written in terms of `R`.

**Data analysis (still worth doing).** GOCT's stratified F1 shows the model predicts 32nd (21.5%) and
24th (26.3%) poorly *even though the 1/48-beat grid can represent them* — so that is a model-difficulty
problem, not representability. Measuring the true subdivision frequency in the raw corpus remains
valuable for setting **loss weights**.

### 7.3 Schema: one decoder step = one row

The decoder emits **one grid row per step**. A step carries:

| Component | Type | Vocabulary |
|---|---|---|
| **Discrete head** | one token | `BAR`, `POS_p` (p = 0..R·t−1), `EOS` |
| **Per-key state heads** | 4 parallel distributions | `none`, `tap`, `hold-head`, `hold-body`, `hold-tail` |

Rules:

- **`BAR` is emitted once per bar, unconditionally**, and marks the start of that bar. It carries no
  index: bar identity comes from the count of `BAR` tokens (sequence position), and musical distance
  from relative position encoding. This keeps the vocabulary bounded regardless of song length and
  makes the bar grid uniform.
- **The `BAR` hidden state is the global memory anchor** (`ARCHITECTURE.md` §6): every later row
  attends to all preceding `BAR` states globally, in addition to a local band of recent rows. A
  `BAR` emitted at the start of bar *k* has already seen bar *k−1*'s rows, so it summarises the most
  recent completed bar as well as the whole history.
- At a `POS` step the four state heads give the row's action. Mask the all-`none` combination at
  sampling — a `POS` step must carry at least one non-`none` state (so a `hold-body`-only row is
  legal and meaningful).
- `BAR` and `POS` are monotonic within the sequence; enforce with a monotonic logits processor
  (cf. Mapperatorinator's `MonotonicTimeShiftLogitsProcessor`, GOCT's time tokens).
- `POS` logits are masked to `[0, R·t)` using the meter of the current bar from the input timing
  schedule.
- **`TS` (time signature) is not a token** — it is *input conditioning*. We are given it; we do not
  generate what we are given. This avoids a generated token that could be wrong and shortens the
  sequence.
- **No `BEAT` token** — the beat is implicit in `POS`.

Example (3/4, positions shown for `R = 48`: one hold with an occupancy refresh, a chord, then a triplet release):

    BAR    POS_0   [L=hold-head, ML=tap,  R=none, MR=none]
    BAR    POS_0   [L=hold-body, ML=none, R=none, MR=none]
    BAR    POS_32  [L=hold-tail, ML=none, R=none, MR=none]   # triplet 8th release at R = 48
    EOS

**Cost of one `BAR` per bar.** `BAR` tokens are ~1 per bar, i.e. ~6 % of a dense 10-minute chart
(~450 vs ~7,200 rows) and still small in absolute terms for sparse charts. The earlier `BAR_n`
"jump" scheme saved those tokens but produced a non-uniform bar grid with no summary for empty bars;
with global bar summaries the uniformity is worth more than the tokens.

#### Why per-key heads rather than one joint action token

A joint token is the prior-art default: GOCT uses 3⁴−1 = **80** combinations
(`none/tap/hold-head` × 4 keys); DDC and ITGPT use 4⁴ = **256**. We instead attach **four small
heads** to the final decoder hidden state:

- **Parameter/statistics win:** 4 × 5 classes vs 80 or 256; weight sharing across keys; adding a
  state becomes a vocabulary change, not a redesign.
- **Emptiness is expressible** as all-`none`, so sparse emission needs no separate "is this row
  empty" decision.
- **Caveat:** the per-key design is *less validated* than the joint token — most prior work uses a
  joint head. Treat it as an ablation (joint 80-way vs 4×5-way).

### 7.4 Hold representation and consistency

States: `none`, `tap`, `hold-head`, `hold-body`, `hold-tail`.

`head` + `tail` fully determine a hold's span. `hold-body` is redundant *information* but is kept
deliberately because it gives the model **an explicit representation of an in-progress hold**:

1. **Occupancy awareness.** The model can see directly that a hand is busy rather than inferring it
   from a possibly-distant head event.
2. **Context survival.** With our 8-bar context window, a long hold's head can fall outside it while
   the hold is still active. Emitting `hold-body` at each bar boundary
   re-asserts occupancy *inside* the window — the model is never more than one bar (≈1.3 s at
   180 BPM 4/4) away from knowing the key is down.
3. **Cheap, learnable regularity.** "A `hold-body` must follow a `hold-head`" and "a `hold-tail`
   ends the hold" are simple local rules that explicitly represent the whole note. This is expected to
   *improve* consistency, not merely tolerate inconsistency.

**Emission rule (training data):** a `hold-body` is generated at each bar boundary strictly between
the head and the tail of a hold, for every key still held. This is deterministic from ground truth,
so training data is fully consistent.

**Rendering rule (authoritative vs informational):** the renderer builds holds from
`hold-head → hold-tail` only and **ignores `hold-body` entirely** when producing the `.osu`.
This is the fallback that guarantees a body token can never corrupt a rendered chart. Repair rules
for malformed output:

- body with no active hold → ignore;
- head with no tail → close at the next head on the same key, or at song end;
- body after tail → ignore.

This mirrors FIGARO's "format-preservation" instinct (structural tokens should not be corruptible by
non-structural ones), though the mechanism differs.

| Scheme | Hold states | Body token? |
|---|---|---|
| GOCT | none / tap / hold-head | no |
| ITGPT (DDR) | none / step / hold-start / release | no |
| **Ours** | none / tap / hold-head / **hold-body** / hold-tail | **yes** |

### 7.5 Sparse emission vs dense grid vs one-shot placement

| Design | Mechanism | Cost |
|---|---|---|
| **(a) Dense grid** | one token per 1/48 slot | ~192 tokens per 4/4 bar even when silent |
| **(b) Sparse event (chosen for Stage 1)** | emit only occupied rows `(BAR/POS, states)` | event-driven, GOCT-style |
| **(c) One-shot placement** | predict the whole `[T, 48]` grid in one pass, then select keys (DDC/DDCL/ITGPT bipartite) | no sequential cost for placement |

Measured token counts for a 4-beat window (sparse assumes 1 `BAR` + 2 tokens per event):

| events/beat | (b) sparse | (a) dense | ratio |
|---|---|---|---|
| ~2 (typical mixed) | 20 | 192 | 0.10 |
| 4 | 36 | 192 | 0.19 |
| 8 | 68 | 192 | 0.35 |
| 16 (max 16th density) | 132 | 192 | 0.69 |

Sparse is ~10× shorter at typical density and never worse than 0.69×. So for an autoregressive
decoder, **(b) is right**; the "wasted empty slots" concern applies only to (a).

**However**, the strongest recent design is (c): ITGPT's placement model produces all step
placements for a song/chunk in one shot (~0.06 s), and only *selection* (which keys) is
autoregressive. Placement need not be sequential; selection does.

**Stage 1 decision:** build sparse AR (b), but structure the output head so the placement step can
later be swapped for a one-shot head. That is a code-organisation change, not an architecture rewrite.

### 7.6 Decisions and open sub-items

**Decided for Stage 1:**

- bar-relative metric grid at `R = 48` positions per beat (GOCT-aligned; 32nds exact);
- `BAR`/`POS` discrete head + 4 per-key state heads; `TS` as input conditioning; no `BEAT`;
- state set `{none, tap, hold-head, hold-body, hold-tail}`; head/tail authoritative, body informational;
- `hold-body` emitted at each bar boundary inside a hold;
- **one `BAR` token per bar**, carrying no index; its hidden state doubles as the per-bar global
  memory anchor (`ARCHITECTURE.md` §6);
- sparse autoregressive emission, with a placement head kept swappable for one-shot.

**Open (tracked):**

1. Measure the true 32nd-and-finer frequency in the raw corpus (validates `R = 48` and sets subdivision loss weights).
2. Per-key heads vs joint 80/255-way action token — ablation.
3. `hold-body` every bar vs every N beats vs head-duration-token-only — ablation.
4. Whether to add an explicit (capped) bar-index or phrase-index embedding on top of relative positions for very long songs.
5. Interaction of `POS` masking with meters that change mid-song (the meter is looked up per bar).

---

## 8. References (key entry points)

**Rhythm-game charting**
- GOCT (osu!mania 4K): Yi, Lee, Lee, *Beat-Aligned Spectrogram-to-Sequence Generation of
  Rhythm-Game Charts*, ISMIR 2023 LBD — https://arxiv.org/abs/2311.13687
- AutoOsu (osu!mania): Lee & Jeong, ISMIR 2023 LBD — https://issyun.github.io/autoosu/
- DDC (DDR): Donahue, Lipton, McAuley, ICML 2017 — https://arxiv.org/abs/1703.06891
- ITGPT (DDR/ITG): O'Malley — https://arxiv.org/abs/2607.14148
- TCP (osu!mania): Hanzen, Halina, Guzdial, AIIDE 2025 — https://doi.org/10.1609/aiide.v21i1.36808
- TaikoNation (Taiko): Halina & Guzdial, FDG 2021
- GenéLive! (Love Live): Takada et al., AAAI 2023
- Mapperatorinator: https://github.com/OliBomby/Mapperatorinator
- osu-diffusion: https://github.com/OliBomby/osu-diffusion

**Symbolic music representation & generation**
- Pop Music Transformer / REMI: Huang & Yang, ACM MM 2020 — https://arxiv.org/abs/2002.00212
- Music Transformer: Huang et al., ICLR 2019 — https://arxiv.org/abs/1809.04281
- Compound Word Transformer: Hsiao et al., AAAI 2021 — https://arxiv.org/abs/2101.02402
- Museformer: Yu et al., 2022 — https://arxiv.org/abs/2210.10349
- Anticipatory Music Transformer: Thickstun et al., 2023 — https://arxiv.org/abs/2306.08620
- FIGARO / REMI+: von Rütte et al., ICLR 2022 — https://arxiv.org/abs/2201.10936
- Composer Vector: Jiang et al. — https://arxiv.org/abs/2604.03333
- PerTok / MidiTok tokenizations — https://miditok.readthedocs.io/en/v3.0.5/tokenizations.html
- Dance Dance Gradation: Tsujino & Yamanishi, ICEC 2018 — DOI:10.1007/978-3-319-99426-0_15
- MusicVAE: Roberts et al., ICML 2018 — https://arxiv.org/abs/1803.05428
- Performance RNN: Oore et al., 2018 — https://arxiv.org/abs/1808.03715
- LakhNES: Donahue et al., ISMIR 2019 — https://arxiv.org/abs/1907.04868
- MusicBERT: Zeng et al., ACL Findings 2021
- Symbolic Music Generation with Diffusion Models: Mittal et al., 2021 — https://arxiv.org/abs/2103.16091

**Audio front-end / transcription / MIR**
- Onsets and Frames: Hawthorne et al., ISMIR 2018 — https://arxiv.org/abs/1710.11153
- MT3: Gardner et al., ICLR 2022 — https://arxiv.org/abs/2111.03017
- wav2vec 2.0: Baevski et al., NeurIPS 2020 — https://arxiv.org/abs/2006.11477
- MERT: Li et al., ICLR 2024 — https://arxiv.org/abs/2306.00107
- Beat This!: Foscarin et al., ISMIR 2024
- Joint beat/downbeat tracking (madmom): Böck, Krebs, Widmer, ISMIR 2016

**Backbones**
- Attention Is All You Need: Vaswani et al., 2017 — https://arxiv.org/abs/1706.03762
- Transformer-XL: Dai et al., ACL 2019 — https://arxiv.org/abs/1901.02860
- Whisper: Radford et al., 2022 — https://arxiv.org/abs/2212.04356

# Project Architecture

> This document is the technical design document, aimed at developers and AI agents. It describes the
> system's technical implementation and is expanded and refined progressively during development.
>
> Companion docs: `SERVER-READINESS.md` (current status and the path to a server run),
> `LITERATURE-REVIEW.md` (rationale; its **section 7 is the authoritative tokenizer spec**),
> `AGENT-WORKFLOW.md` (process), `DEVELOPMENT-LOG.md` (running decisions/problems).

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

**Reader.** `src/vc4k/corpus.py` streams the WebDataset tar over HTTP, pairs each JSON with its audio
by key, keeps only usable osu!mania 4K charts (parseable, >= `MIN_NOTES` notes, zero
`count_collisions`, and `has_sane_timing` so no bar is shorter than one beat), and caches them under
`data/vc4k/samples/`; `scripts/fetch_corpus.py` is the CLI. The endpoint honours the standard
`HF_ENDPOINT` environment variable. `huggingface.co` resets from the dev machine, so the mirror is
used: `HF_ENDPOINT=https://hf-mirror.com` (see `DEVELOPMENT-LOG.md`). Training on the live corpus is
under `data/vc4k/samples/`; the older numeric folders in `data/goct_samples/` remain usable
fixtures.

**Local layout.** `data/` is git-ignored. GOCT's Stage 0 fixtures live in `data/goct_samples/`;
**our project's data lives under `data/vc4k/`** (`samples/`, `mel/`, `out/`) so the two never mix. Of
the `data/goct_samples/` fixtures, only the numeric-named folders come from the HF dataset; the rest
(Longinus, Regret, You-Are-My-Hero, empty_test, gen_v128) are hand-made test cases and are **not**
representative of the corpus.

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
- one decoder step = one row: `{BAR, POS_p}` discrete head + **4 per-key state heads** over
  `{none, tap, hold-head, hold-body, hold-tail}`; there is **no EOS token** — the head emits the
  content bars and then a **closing `BAR`**, and decoding is fixed-length (the bar count is known);
- one **`BAR` token per bar**, no index; its hidden state doubles as the per-bar global memory
  anchor (§6). The decoder sequence is **unbounded** — a whole chart is one sequence;
- `TS` (meter) is **input conditioning**, not a generated token;
- holds: `head`/`tail` authoritative, `body` informational; `body` emitted at each bar
  boundary inside a hold.

## 5. Audio front-end

**Baseline:** beat-aligned mono log-Mel (GOCT: 80 bins, FFT/window 512, hop = 1/48 beat). One mel
frame per 1/48-beat slot is computed at that slot's sample offset, so frames are grid-aligned by
construction.

**The 1/48 grid is an output resolution, not an encoder resolution.** The decoder's `POS` head
places events on the grid; the encoder only has to locate onsets. The transformer therefore runs at
a much lower rate than 1/48:

1. **Conv stem** (wav2vec2/ConvNeXt-style): a configurable stack of `Conv -> GroupNorm -> GELU`
   blocks (`--stem-strides`, e.g. `1,2,2,2` or `4,2,2`) drops the rate to ~**4–6 tokens/beat**; the
   total stride is their product and stride-1 blocks keep a residual. Cost is linear in frames. The
   legacy two-conv stem (one stride-1, one strided) remains available with `--stem-strides ""` for
   old checkpoints. **All tokens share the same conv weights** (one `nn.Conv1d` kernel applied at
   every step); `GroupNorm(1, C)` is a per-sample global normalisation, and only `enc_pos` is
   position-specific. With strides `1,2,2,2` and kernel 5 the receptive field is
   `1 + Σ(k-1)·Πs = 33` mel frames ≈ **0.69 beat**, ~4× the 8-frame stride, so sub-token onset
   detail is aliased into the token features rather than discarded. Why the stride is left at 8 and
   where the fine-rhythm fix lives: [PLAN-STYLE-FIXES.md](PLAN-STYLE-FIXES.md) workstream C.
2. **Banded self-attention** (implemented; `attention.py`): each token attends to a local band,
   symmetric in time because audio is non-causal, and only the allowed keys are scored.
3. **Bar-level summaries**: one pooled summary per bar, attended globally. Quadratic in *bars*, not
   frames, so it stays cheap even for 10-minute songs.

The **whole song is encoded in one pass** (no windowing); the encoder output is reused by every
decoder step.

**Ablation:** Mel vs MERT vs Mel+MERT fusion; memory rate ({4, 6, 12} tokens/beat); band width.

## 6. Model architecture

**Stage 1 (reference GOCT):** encoder–decoder transformer, small. GOCT used 3 + 3 layers, hidden 256,
8 heads; larger models did not help. Encoder over beat-aligned audio features; decoder autoregressive
over the row schema of §4.

**Conditioning:** difficulty + BPM/meter/offset schedule. The conditioning *interface* (prefix tokens
vs FiLM/AdaLN) affects the model signature and must be fixed early even though style conditioning is
implemented at Stage 4.

**Long context (decided — supersedes the earlier 8-bar sliding window).** There is **no sliding
window and no decoder pre-fill**. The whole song is encoded once and the whole chart is generated as
**one continuous causal sequence**; every bar is generated exactly once. What is bounded is the
**attention span**, not the sequence length.

- **Local band + global summaries.** Each decoder row attends to (a) a local band of the most recent
  `B` rows and (b) the `BAR` hidden states of *all* preceding bars (the global memory anchor of §4).
  Encoder tokens use the same local + bar-summary pattern; only self-attention is banded - decoder
  cross-attention is dense over the whole encoder memory.
- **Receptive field.** With `L` layers and band `B`, the local receptive field is ≈`L·B` rows; the
  global summaries supply everything older in compressed form.
- **KV cache.** The **self-attention** KV is banded, so inference keeps a rolling buffer of the
  last `B` rows plus every preceding `BAR` row. **Cross-attention is dense over the whole encoder
  memory** (no `memory_mask` is passed to the decoder layer), so each row scores all
  `audio_tokens + bars` memory keys: per-row cost is `O(memory)`, not constant, and a whole-song
  decode is `O(rows × memory)` — **quadratic in song length**, unlike the banded self-attention.
  The encoder memory is bounded by `max_audio_tokens + max_bars`.
- **Cost.** The banded figure below is for **self-attention only**. For a 10-minute 4/4 song at
  180 BPM (~7.2 k rows, 450 bars, `B`≈16), flat self-attention is ~52 M entries/layer versus
  ~3.4 M for band + summaries; cross-attention is a further `rows × (audio + bars)` ≈ 27 M
  entries/layer, and the align loss materialises those weights (`need_weights=True`).
- **Why not windows.** Windowed generation with pre-fill introduces hard seams, recomputes
  overlapping audio, trains on ground-truth prefixes that are model outputs at inference (exposure
  bias), and has no global state at all. Band + summaries keeps the good part (bounded attention) and
  drops the rest; measurements and the rejected alternative are in `DEVELOPMENT-LOG.md`.
- The **ITGPT-style hierarchical encoder is still deferred**: local + global attention already keeps
  cost near-linear, and a full pyramid only pays off beyond our target lengths.

**Status (implemented).** Whole-song training (the default; `--crop` for windows), the rolling KV
cache and genuinely sparse banded self-attention live in `model.py`/`attention.py`; per-bar
summaries are meter-aware. `attention.py` scores only the allowed keys (audio window + summaries;
decoder window + preceding BARs), so training is `O(T*(band+bars))` instead of `O(T^2)`;
`--attention dense` keeps the old `T x T` reference masks. Still missing: batched/padded examples and
GPU support (see `SERVER-READINESS.md` sections 2-3).

**Output heads:** discrete `BAR/POS` head + 4 per-key state heads. Keep the placement step
swappable for a one-shot bipartite variant (§7.5).

## 7. Training

- **Sequences:** one whole song per training sequence (no windowing); banded attention scores only
  the allowed keys (`attention.py`). `--accum N` averages N micro-batches per optimizer step
  (padding-free effective batch); variable-length padding/bucketing is still open.
- **Hardware:** `--device` selects `cuda`/`cpu` (default `auto`); `--amp` enables autocast +
  GradScaler on CUDA.
- **Loss masking:** per-head cross-entropy over **every** target row (padding excepted). Do not copy
  GOCT's `model_output[:,:,-50:]` restriction, which likely explains its weak sparse-chart results.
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

- **Single autoregressive pass over the whole song** — no window loop.
- Monotonic `BAR`/`POS` masking; `POS` masked by the current bar's meter.
- **KV cache:** rolling buffer of the last `B` rows + persistent bar-summary KV; cross-attention
  reads the local encoder slice, so memory and per-row latency stay bounded as the song grows.
- Post-processing: head/tail hold pairing with the repair rules of §7.4; validity and density checks.
- Output: an `.osu` mania file.

**Status (implemented).** `generate(use_cache=True)` (the default) and `scripts/generate.py` do a
single pass over the whole chart with the incremental cache; `--crop` is only for fast CPU smoke
tests. `--device` (default `auto`) runs either CLI on a GPU.

## 9. Evaluation

- GOCT-style stratified micro-F1 (per subdivision, incl. 24th/32nd) + the column-exact counter.
- A difficulty regressor for conditioning fidelity.
- A style classifier (later stage).
- Playability heuristics / a learned playability model.
- Human A/B against GOCT / AutoOsu / Mapperatorinator.

## 10. Staged plan

    Stage 0  Reproduce GOCT as the baseline
    Stage 1  Our audio front-end + whole-song banded attention with per-bar summaries + our tokenizer (bar-relative grid, per-key heads)
    Stage 2  Musical position: tempo / meter change + triplets (folded into Stage 1 schema; validate here)
    Stage 3  Difficulty fidelity + sparse-chart handling
    Stage 4  Style control (conditioning first; latent steering if needed)
    Stage 5  Polyrhythm, long-form consistency, playability

## 11. Open questions

1. Context mechanics: local band width `B`, number of layers (receptive field ≈ `L·B`), and whether bar summaries need a phrase level for longer songs.
2. Encoder memory rate (tokens/beat) vs onset fidelity.
3. Single-model sparse AR vs bipartite placement + selection (see §7.5).
4. True 32nd-and-finer frequency → whether to add a PerTok-style sub-grid.
5. Per-key heads vs joint action token — ablation.
6. Conditioning interface: prefix tokens vs FiLM, and its style-control extension.
7. Sparse low-difficulty handling.
8. Playability evaluation.
9. Mel vs MERT vs both.

## 12. Document map

| Doc | Role |
|---|---|
| `ARCHITECTURE.md` | this file — technical design |
| `LITERATURE-REVIEW.md` | literature mapping; **section 7 tokenizer spec**, 5b context, 5c metrics, 6b positioning |
| `LITERATURE-NOTES.md` | supplementary per-paper notes (optional reading) |
| `DEVELOPMENT-LOG.md` | running history of decisions and problems |
| `CHANGELOG.md` | important changes |
| `GOCT-INFERENCE.md` | how to run GOCT (Stage 0) inference on one song |
| `HPC.md` | how to reach the cluster and submit Slurm jobs |
| `SERVER-READINESS.md` | current status, done/not-done by stage, and the path to a server run |
| `AGENT-WORKFLOW.md` | agent workflow and conventions |
| `../README.md` | concise setup / training / inference guide |

**Code layout.** Stage 0 and our code are kept apart:

| Path | Role |
|---|---|
| `src/vc4k/` | our code: parser, timing, tokenizer, audio, dataset, model, train, evaluate, corpus |
| `src/vc4k/osu_writer.py` | shared note → `.osu` helpers (ours, used by the tokenizer too) |
| `scripts/` | our entry points: `setup_env.sh`, `fetch_corpus.py`, `train_stage1.py`, `generate.py`, `analyze_corpus_stats.py` |
| `goct/` | **Stage 0 only, root-level**: `bridge`, `data`, `infer`, `render`, `setup_env.sh`, `fetch_samples.py`, `patch_cpu.py`, `tests/` |

# Development Log

> Running record of key decisions, problems encountered, and temporary TODOs, as required by
> `AGENT-WORKFLOW.md`. Not a changelog: for shipped changes see `CHANGELOG.md`.

## Design round — token & position representation

**Context.** Settled the output/tokenizer design before writing `ARCHITECTURE.md`. Goal was to
depart from GOCT on three axes (audio front-end, longer context, musical position) without
over-engineering Stage 1.

**Key findings (verified from source, not assumed).**

- osu's `.osu` `[TimingPoints]` carries `meter` (beats per measure, integer, not restricted to
  powers of two), so BPM/offset/meter are *given* at train and test time — we never infer them.
- GOCT's parser reads `meter` and computes `(bar, position-in-bar, beat phase)` correctly
  (`osutoddc.py:112,239,246`), then **discards it**: the encoder in use emits only beat/time/action
  tokens, and `bar_token = 177` is dead code.
- **Terminology correction (added after review).** "1/48" is ambiguous and the two readings differ by 4×. **1/48 of a beat** = 48 positions/beat (GOCT, ITGPT) and **does** represent 32nds; **1/48 of a whole note** = 12 positions/beat (FIGARO/REMI+) and represents 16ths/triplets/24ths but **not** 32nds (they land at 1.5 positions). An earlier draft conflated the two.
- **Confirmed:** 48 positions per beat (GOCT-aligned; 32nds exact).

**Decision.** Adopt a bar-relative metric grid at **`R = 48` positions per beat** (GOCT-aligned; 32nds exact) with a `{BAR_n, POS_p, EOS}` discrete
head plus 4 per-key state heads over `{none, tap, hold-head, hold-body, hold-tail}`. `TS` is input
conditioning. Sparse autoregressive emission for Stage 1, with the placement head kept swappable for
a one-shot bipartite variant. Full spec: `LITERATURE-REVIEW.md` §7.

**Open.** See `LITERATURE-REVIEW.md` §7.6 and `ARCHITECTURE.md` §11.

**Next.** Stage 0: reproduce GOCT. In parallel, run the subdivision-frequency analysis on the raw
corpus (decides the 32nd-note question).

## Design round — context strategy (superseded)

> **Superseded** by "Design round — long-form context" below.

**Decision.** A **sliding window of 8 bars** with overlap, sized in **bars rather than seconds**. Flat
encoder over beat-aligned features + a multi-rate conv stem (no hierarchy at this size). Continuity
across windows via overlap plus a bounded decoder prefix of previous rows.

**Rationale.**

- Bars align with musical structure and keep the musical context per sample constant across tempo and
  meter: with beat-aligned frames, frames per bar = `48 × meter`.
- 8 bars of 4/4 = 32 beats = 1536 frames at 1/48 resolution ≈ 384 tokens after a 4× conv stem —
  comfortably affordable for a flat encoder.
- 8 bars is also ITGPT's Level-4 chunk (`C4 = 32 beats`), a validated scale.

**Rejected (for now).** The ITGPT-style hierarchical encoder (beat → bar → phrase → global): its
payoff is at much longer contexts (>16–32 bars) and the added complexity is not justified at 8 bars.

**Open.** Ablate 8 vs 16 bars.

## Recon — Stage 0 feasibility and data sources

**Stage 0 (run GOCT inference without retraining) is feasible.**

- Pretrained checkpoints are published (~300 MB zip on Google Drive); the inference scripts
  (`metrics_cond_centered_AR.py`, `metrics_timing_AR.py`) load a checkpoint and run
  `model.eval()` — no training required.
- Eval inputs (`AudioChartTwoBeatSongDataset`) are: a split JSON + an `.h5` mel file + the
  `.osu.json` files (from `converter.py`) + `.beat.json` (beat-to-sample map). The similarity index
  is **not** used.
- The daunting costs ("return tomorrow", ~30 h, ~40 GB) apply only to the **full 5494-chart corpus**.
  The similarity-matrix code is now stubbed to `np.zeros` (`make_similarity_matrix.py:79-81,102`),
  so per-song preprocessing is just conversion + beat-to-sample map + mel — minutes for a few songs.
- Blockers: torch is not installed and the pinned torch 1.13.1 likely has no Python 3.14 wheels;
  inference hardcodes `'cuda:0'` (needs a CPU patch on this machine); checkpoint lives on Google Drive.

**Data sources assessed.**

- `project-riz/osu-beatmaps` (HF): WebDataset, **213,068 beatmaps / 46,386 audio tracks**;
  `original` 220 GB, `compressed` **79 GB** (64 kbps mono Opus). Each sample = audio + JSON whose
  `beatmaps[].content` is the **full`.osu` text**, plus osu! API v1 metadata including `mode`,
  `difficultyrating`, `favourite_count`, `playcount`, `rating`, `approved`, `diff_*` and packs.
  Current to 2025-12-31. **Streamable via HTTP range requests** (verified), so no full download needed.
- MuG Diffusion dataset page: a table of ~800 curated osu!mania charts (osu IDs) with **no bulk download
  link**. Best used as a benchmark/comparison set.
- Direct osu API: freshest data and the most complete labels, but needs credentials, rate-limit handling
  and `.osz` retrieval.

**Proposed.** Stream the HF dataset as the primary corpus (filtered to mania 4K); use the MuG Diffusion
list plus GOCT's test split for evaluation; defer direct-osu ingestion until we need fresher data.

## Stage 0 — environment and compatibility

**Environment built (GOCT-only).** `goct/setup_env.sh` creates `.venv-goct`, kept separate
from the project's future environment. A venv cannot change the interpreter version, but none was
needed: **Python 3.14 + torch 2.9.1+cpu** — a `cp314` Linux wheel exists. The pin
`torch==2.9.1+cpu` matters, since with `--extra-index-url` pip would otherwise prefer PyPI's newer
CUDA build. The audio stack (numpy/scipy/h5py/soundfile/librosa) installs cleanly.

**Samples.** `goct/fetch_samples.py` range-fetches the front of one HF shard and parses the
tar in memory, so the dataset itself is never downloaded. 10 mania-4K beatmaps (audio + full `.osu` +
metadata) are in `data/goct_samples/`.

**Compatibility findings — Stage 0 is not zero-code** (no modeling, but real glue):

1. **Package-name collision.** GOCT's top-level package is named `code`, which shadows the stdlib
   `code` module. `torch` imports `pdb`, `pdb` imports `code`, and the shadowing raises
   `AttributeError` during `import torch`. Worked around in `goct/bridge.py` by
   pre-importing the stdlib module and loading GOCT's package under the alias `goct_code`.
2. **Hardcoded CUDA.** Both model definitions
   (`code/model/gorstconditionininput.py` and `...timing.py`) hardcode `'cuda:0'`.
   `goct/patch_cpu.py` (idempotent; re-run after any re-clone) makes them read
   `VC4K_DEVICE`, default `cpu`.
3. **Per-song preprocessing** (`goct/data.py`) and a greedy generation driver
   (`goct/infer.py`), bypassing GOCT's full-corpus pipeline and its `text_replacer`
   `OSUFOLDER` rewriting. A fourth shim was needed here: `np.AxisError` was removed in numpy 2.x,
   and GOCT catches it.

**Verified.** GOCT's model constructs and runs a forward pass on CPU: **8,890,178 parameters
(8.89M)**, output shape `(B, T, 178)`. The `TwoTwoEncoder` tokenizer loads too, so CPU inference
is practical.

## Stage 0 — reproduced on CPU

**Result.** GOCT's released osu!mania model runs end-to-end on CPU (Python 3.14, torch 2.9.1+cpu).
Onset-F1 over five songs:

| song | fine difficulty | F1 |
|---|---|---|
| Ta9-5 - Positive (feat. Looci) | 4.25 | 0.8792 |
| Ta9-5 - Positive (feat. Looci) | 2.15 | 0.8839 |
| Ta9-5 - Positive (feat. Looci) | 3.51 | 0.8617 |
| Ta9-5 - Positive (feat. Looci) | 2.81 | 0.8796 |
| toby fox - Heartache | 1.52 | 0.8322 |

Mean `~0.87`, in line with the paper's 84.6% osu!mania micro-F1. A full song takes ~30 s on CPU.

**Two bugs found while reproducing (both worth remembering):**

1. **Wrong model class.** `conf/model/mel.yaml` names `GorstFineDiffInDecoderInput`, but the
   released `mel` checkpoint was actually trained with
   `conf/model/finediffdecoderprelnbipast.yaml` — the same class plus
   `bidirectional_past_context: True`. Loading the `...Timing` variant (identical parameter
   shapes, different forward) gave degenerate output that stopped at the first decoder step.
2. **Empty early windows are correct.** GOCT's bundled `generated.zip` shows their own model also
   emits `tensor([])` for intro windows; `F1 = 0` there is `0/0`, not a failure.

**Observation for our own design.** `train_cond_centered.py` applies loss only to the **last 50
decoder positions** (`model_output[:,:,-50:]`), which is a plausible contributor to GOCT's known
weakness on sparse charts. Worth keeping in mind when we write our training objective.

**Stage 0 artefacts.** `goct/bridge.py` (package-name and device bridge),
`goct/data.py` (per-song preprocessing), `goct/infer.py` (greedy generation +
F1), `goct/render.py` (token-to-`.osu` renderer), and `goct/setup_env.sh` /
`fetch_samples.py` / `patch_cpu.py`.

## Renderer and timing-only charts

**Rendering implemented** (`goct/render.py`, `--render-dir`). It decodes the generated
token stream to beats, converts beats to milliseconds with our own `TimingSchedule`, and
writes a v14 mania `.osu` reusing every non-`[HitObjects]` section from the source file.
Unlike GOCT's `gen_to_beatmap_all.ipynb` it works from the token structure (not console
logs) and decodes columns in the **encoder's own** combination order: the notebook's
`action_token_to_actions` reverses the base-3 digits and therefore does not invert the
encoder, mirroring the columns. Rendered output validated by re-parsing: 0 invalid objects,
holds present, columns balanced.

**Timing-only charts supported.** GOCT's `osu_to_ddc` indexes `notes[-1]` and requires a
`Creator` field, so it cannot parse a metadata-only `.osu`. Since the model never sees the
notes, `goct.data.preprocess_sample` now detects an empty `[HitObjects]` and builds the
intermediate JSON itself (reusing GOCT's timing helpers) with a beat-to-sample map derived
from the audio duration. `--difficulty` overrides the conditioning value, which matters
because GOCT's lookup falls back to `2.00` for unknown beatmap IDs.

**Still open.** The hold ambiguity is inherent to GOCT's format (hold-end shares a token
with tap); our own tokenizer removes it with an explicit `hold-tail`. GOCT's own bundled
reference logs were not used as a numerical baseline beyond the paper's 84.6%.

## osu!(lazer) v128 support

**Issue.** osu!(lazer) writes `osu file format v128` while osu!(stable) writes `v14`.
GOCT's own parser hard-rejects anything that is not v14 (`osuparser.py:154`), and lazer
files also carry a UTF-8 BOM.

**Fix.** Our parser tolerates the BOM and reports the true version. For preprocessing we
transparently write a temporary v14 copy (`goct.data.goct_compatible_copy`), hand *that* to
GOCT, and delete it afterwards — the notes never reach the model, so the swap is
behaviour-preserving. Rendering copies the source sections verbatim, so the output keeps the
source's version; `--format-version` (14 or 128) forces one instead.

**Constraint.** The input must still be **osu!mania** (`Mode: 3`) with `CircleSize: 4`.
GOCT raises `NotManiaFileException` / `Not4KException` otherwise, and its parser chokes on
a standard map's 11-field slider objects before it even reaches that check.

Verified end-to-end: a BOM + v128 notes-less mania file generated 691 notes and packaged an
`.osz` keeping `v128` with a real MP3.

## Design round — long-form context (supersedes the sliding window)

**Trigger.** Reviewing the inherited sliding-window + decoder-prefill design (`LITERATURE-REVIEW.md`
§5b: Mapperatorinator uses a ~16 s window, 90 % overlap, 50 % decoder pre-fill at ~219 M params). The
question was whether that shape fits *our* constraints.

**Measurements (13 local 4K charts).**

- **Charts are sparse.** Decoder rows per song range from 346 to 3,098 (Longinus, 247 bars: 3,098);
  typical ~700. A chord is one row regardless of how many keys it holds.
- **Audio is dense.** Mel frames at 1/48 beat: 10 k–46 k; after a 4× stem, 2.6 k–11 k tokens. The
  chart stream is therefore 10–40× shorter than the audio stream.
- **`R = 48` is lossless for real charts.** Over 22,964 note and hold-end times, the maximum
  deviation from the nearest 1/48 slot was **1.0 ms** (median 0.53 ms; none above 1 ms, none above a
  quarter slot) — i.e. only osu's integer-ms storage, not musical off-gridness. So encoding ground
  truth is `round(beat·48)` and there is **no re-snap step**. Charts genuinely using 1/64 or finer
  are not representable and must be detected and filtered — a data-health metric, not a rendering
  step.

**Problem with the inherited design.** Pre-fill and overlap exist to bound a *decoder* sequence that
for us is already short. They import: error compounding (ground-truth prefix in training, model
output at inference), hard seams, no global state, and 2–10× recomputation.

**Decision.** **No cutting and no sliding window.** Encode the whole song once and generate the whole
chart as **one continuous causal sequence**. Bound the **attention span**, not the sequence:

- each decoder row attends to the last `B` rows plus the hidden states of **all preceding `BAR`
  tokens** (the global memory anchor);
- the encoder uses the same local + bar-summary pattern; decoder cross-attention is banded by bar;
- inference keeps a **rolling KV buffer** (`B` rows) + persistent summary KV, so memory is
  `O(B + bars)` and per-row latency ~constant; total time is linear in rows;
- because attention is banded, whole-song training is affordable (~3.4 M vs ~52 M attention
  entries/layer for a 10-minute song).

**Consequences.** The decoder sequence is unbounded, so `BAR` carries **no index**: emit exactly one
`BAR` per bar and let sequence position plus relative position encoding supply bar identity. This
makes the bar grid uniform and gives every bar a summary, at ~1 token/bar (~6 % of a dense
10-minute chart).

**Honest limits.** Banding bounds the *receptive field*; global detail survives only through
summaries. Summary count grows with bars, so per-row cost is `O(B + bars)` — effectively constant in
our range, but not asymptotically. A phrase-level summary (bar → phrase) would be the fix if that ever
matters.

**Rejected.** (a) Sliding window + pre-fill (Mapperatorinator) — reasons above. (b) Full flat
attention over the whole song — quadratic and unnecessary for typical songs; retained as a Stage 1
default setting while the banded path is validated.

**Open.** Band width `B` vs depth (local receptive field ≈ `L·B`); encoder memory rate vs onset
fidelity; summary granularity (bar vs bar+phrase); first/last-bar handling.

## Stage 1 — tokenizer implemented

**Built.** `src/vc4k/tokenizer.py` implements the §7 schema: one `BAR` per bar, `POS(p)` rows with
four per-key states over `{none, tap, hold-head, hold-body, hold-tail}`, `EOS` at the end.
`hold-body` is emitted at every bar boundary strictly inside a hold and ignored on decode. Encoding is
`round(beat * R)` at `R = 48`; `decode_notes` rebuilds the grid from `(bar, pos)` via the new
`TimingSchedule.bar_start_beat` / `meter_of_bar`, and `render_tokens_to_osu` writes the chart.
**45 tests pass.**

**Round-trip (structural, 13 local 4K charts).** Comparing grid cells `(bar, pos, column)` rather than
milliseconds (the latter differ by ≤1 ms because of osu's integer-ms storage):

- **12 of 13 charts round-trip exactly** — taps, holds, chords, bar lines, and POS masking all agree.
- The exception is **Longinus**: 757 notes are exact duplicates (same column, same timestamp), plus 8
  same-cell conflicts (overlapping holds; a hold end sharing a slot with a tap).

**Representability limit (matters for the corpus filter).** A key has one state per cell, so two
objects in the same key+slot cannot both be represented. `count_collisions` reports how many such
objects a chart contains: **0 for 12/13 local charts**, 765 for Longinus. The corpus reader should
reject or de-duplicate such charts rather than silently drop notes. `_STATE_RANK` gives the fallback
precedence (head/tail > tap > body) for any that slip through.

**Fixed while testing.** Charts whose first note precedes the first uninherited timing point produce
negative bars; the encoder now starts at `first_bar_of()` and `decode_notes(..., first_bar=...)`
restores them. Previously those notes were silently dropped (You-Are-My-Hero lost 23).

## Stage 1 — audio front-end

**Built.** `src/vc4k/audio.py`: one log-Mel frame per 1/48-beat slot (`slot_times_ms`), computed by
taking GOCT's 512-sample window at each slot's sample offset, power spectrum, mel filterbank, log10.
`log_mel_for_song` covers the whole audio; edges are zero-padded, so slots before the first timing
point still produce finite frames. **50 tests pass.**

**Verified against GOCT** (local sample `255431_610383`). Our mel reproduces GOCT's
`make_mel_for_whole_file` **exactly** (correlation 1.0, mean absolute difference 0.0) once two GOCT
quirks are accounted for:

1. **GOCT's mel filterbank uses `sr=22050`.** `make_mel_for_whole_file` calls
   `librosa.feature.melspectrogram(S=fftd.T, n_mels=80)` without `sr`, so librosa builds the mel
   filters for 22050 Hz even when the audio is 48 kHz (its `beat_to_sample_map` uses the true `sr`).
   The frequency axis is therefore wrong; **we use the true sample rate**.
2. **GOCT's beat 0 is 4 beats before the first uninherited timing point.** For this chart the ddc
   `offset` is `-956.43 ms` while the `.osu` first timing point is at `415 ms` — exactly 4 beats
   apart. Our `TimingSchedule` puts beat 0 at the first timing point (self-consistent, and what the
   tokenizer's `bar_pos` uses).

Both are compatibility notes, not defects in our front-end. If GOCT-parity mel is ever needed for a
direct comparison, set the filter `sr` to 22050 and shift the origin by GOCT's `offset`.

## Stage 1 — banded attention, evaluation, and the end-to-end gate

**Banded attention + summaries implemented** (`model.py`). The decoder self-attention mask keeps a
local band of the most recent rows plus **all preceding `BAR` tokens** (the per-bar global
summaries); the encoder takes an optional symmetric local band. `band=None` reproduces full causal
attention, so the earlier behaviour is a config rather than a second code path.

**Evaluation implemented** (`evaluate.py`). Events are `(bar, pos, column, kind)` with
`kind in {tap, hold-head, hold-tail}` (hold-body excluded, matching the render rule) and are grouped
by the note value implied by `pos` within the beat (quarter / 8th / triplet-8th / 16th / 24th / 32nd
/ ...). `evaluate_tokens` returns overall micro-F1 plus the per-subdivision breakdown, mirroring
GOCT's counter.

**Stage 1 gate passes end-to-end** (`tests/test_pipeline.py`): synthetic audio file -> log-Mel ->
bar crop -> tiny model trained with the banded mask -> greedy decode -> `evaluate_tokens` gives
**micro-F1 1.0**. **69 tests pass.**

**Encoder global summaries added.** The encoder now also gets one pooled summary token per bar
(`tokens_per_bar = R * meter / conv_stride`), fully connected to every audio token, so both
modalities are local band + global summaries.

**Still open (beyond the stated Stage 1 objective).** A streaming HF corpus reader and multi-song
training remain before any server run; the model is validated only by the overfit-one-song gate, and
`generate` recomputes the prefix each step (no KV cache).

## Corpus reader (and an HF network blocker)

**Reader built.** `src/vc4k/corpus.py` streams the WebDataset tar over HTTP, pairs each JSON with
its audio by key, and keeps only usable osu!mania 4K charts (parseable, >= 50 notes, zero
`count_collisions`). `scripts/fetch_corpus.py` fetches into `data/vc4k/samples/`. Verified offline
against a synthetic tar fixture covering PAX long names, mania / 7K / standard filtering and
collision rejection. **76 tests pass.**

**Blocker: huggingface.co is unreachable from this machine.** `example.com` returns 200, but every
request to `huggingface.co` resets (`Recv failure: Connection reset by peer`); DNS returns only IPv6
addresses, forced IPv4 and HTTP/1.1 fail the same way, and `hf-mirror.com` times out. The live
streaming path therefore could not be exercised. Local training uses the 10 pre-fetched HF charts in
`data/goct_samples/` (numeric folders) until access is restored.

## Stage 1 — first multi-song training pass (CPU, local HF charts)

**Setup.** `scripts/train_stage1.py` builds 2-bar examples from the 10 HF-derived charts in
`data/goct_samples/` (numeric folders), caches mel under `data/vc4k/mel/`, trains with the banded
mask (band 16, encoder band 64) and saves `data/vc4k/out/stage1.pt`. Mel generation is vectorized
(~0.7 s per song).

**Result (300 steps, 1.18 M params, CPU).** 420 train / 79 validation examples; train loss
13.10 -> 1.85 and validation loss 13.70 -> 2.94. Greedy decode on one validation example gives
micro-F1 0.00 (3 predicted events vs 12 reference). A longer run (2500 steps, 2.22 M params) reached
train loss 13.79 -> 1.10 and validation 14.64 -> 2.82; its greedy decode produced a well-formed but
much sparser stream (BAR POS0 POS96 BAR POS0 EOS), so micro-F1 stayed 0.00. The learned structure
confirms the model and schema are wired correctly; the content needs a real training run. Greedy
decode now also enforces the "a POS row carries at least one non-none state" rule
(LITERATURE-REVIEW.md 7.3), which it previously violated.
micro-F1 0.00 (3 predicted events vs 12 reference). The multi-song loop works and learns, but 300 CPU
steps are nowhere near a usable chart; the Stage 0 overfit gate is what validates the plumbing.

**Versus the Stage 0 baseline.** GOCT's released model scores ~0.87 onset-F1 on five songs on this
machine. Ours is not yet comparable: it needs a real training run on the server, and `generate` still
recomputes the prefix each step. The corpus reader is ready but live HF access is blocked here.

## Live corpus access via an HF mirror

**Blocker resolved.** `huggingface.co` still resets the TLS handshake from this machine, but the
standard mirror `hf-mirror.com` is reachable (it redirects to a signed `cas-bridge.xethub.hf.co`
URL, which streams normally). `corpus.py` now reads the **`HF_ENDPOINT`** environment variable
(default `https://huggingface.co`), matching the convention used by `huggingface_hub`, so an
endpoint can be selected without editing code:

    HF_ENDPOINT=https://hf-mirror.com python scripts/fetch_corpus.py --count 200

A `User-Agent` header was added for good measure. `test_corpus.py` covers the override by
reloading the module under `monkeypatch.setenv`; **78 tests pass.**

**First live fetch.** 200 usable 4K mania charts (205 including the earlier five) in a few minutes,
255 MB under `data/vc4k/samples/`. This exercises the previously untested live path end to end:
HTTP streaming, PAX long names, and JSON/audio key pairing all worked. Compressed shards are
`compressed/data-000000.tar` (1.07 GB each); the reader stops once `--count` charts are saved, so
only a small prefix of the shard is read.

**Decoding note: 40/205 files need ffmpeg.** The compressed split is Ogg Opus, sometimes named
`.ogg` and sometimes `.mp3` (the name comes from the chart's `AudioFilename`). libsndfile reads
165/205 in full but reports the other 40 as "supported file format but file is malformed" part-way
through the stream (`sf.info` succeeds, so it is a read-path limitation, not corrupt audio;
`ffprobe` reads them fine). `load_mono` now falls back to the system `ffmpeg` (raw f32le pipe,
mono, resampled) when soundfile raises, and `train_stage1.py` also skips any chart whose audio
still fails instead of aborting the run. **79 tests pass** (a new test forces the fallback by
monkeypatching `soundfile.read` to raise, and skips when `ffmpeg` is absent).

## Stage 1 — first run on the live corpus, and two crashing bugs

**Bug 1: crops past the end of the audio produced empty mel.** The first training attempt on the
205-chart corpus crashed in the conv stem (`Calculated padded input size (4), kernel size (5)`);
the real cause was a **zero-length mel crop** (`padded 0 + 2*2 = 4`). `crop_mel` sliced
`mel[slot0:slot1]`, so bars past the end of the audio returned fewer rows and sometimes none.
It now pads (or truncates) every crop to exactly `slot1 - slot0` rows, so a crop always has the
length its token stream implies.

**Bug 2: pathological timing produced sub-beat bars.** 16/205 charts (e.g. `596105_1260592`) have
hundreds of uninherited timing points packed inside single beats. Because every uninherited point
starts a new bar (the GOCT convention), `TimingSchedule` gives these charts bars ~0.02 beats long,
so a "2-bar" crop is 2-4 slots. New `timing.has_sane_timing` requires every timing boundary to
span at least one beat per bar it introduces; the corpus filter rejects such charts
(`is_usable`), `examples_for_chart` additionally skips any sub-beat crop, and `train_stage1.py`
skips the chart when `has_sane_timing` is false. So the README claim that these are parseable is
kept, but they are not trained on.

**Result (3000 steps, d_model 96, 2 layers, band 16 / enc band 64, CPU).** 8421 train / 2257
validation two-bar examples from the sane charts, split by beatmapset so 14 held-out songs never
appear in training. **Train loss 13.67 -> 1.55, validation loss 13.99 -> 1.78.** Greedy decoding 8
validation examples gives **mean micro-F1 0.2268** (127 predicted events vs 152 reference). This is
the first non-zero chart F1 from the real corpus (the 10-chart run stayed at 0.00), but it is not
competitive yet: Stage 0 GOCT scores ~0.87 on its own onset-only counter, while ours is the stricter
`(bar, pos, column, kind)` micro-F1 over taps and hold heads/tails. The model also under-produces
events (16 predicted for several examples whose references have 20+).

**82 tests pass** (new tests cover past-end crop padding, the sub-beat crop skip, and the
`is_usable` timing rejection). Checkpoint and log: `data/vc4k/out/stage1_real.pt` /
`stage1_real.log` (git-ignored).

**Next.** A server run at larger scale (the corpus and reader are ready), a KV cache for
`generate` (it still recomputes the prefix each step), and per-subdivision F1 in the eval report.

## Repository layout: Stage 0 separated, and a README

**Stage 0 moved out of the main tree (then to the repo root).** The final layout is a root-level
`goct/` holding the GOCT reproduction code (`bridge.py`, `data.py`, `infer.py`, `render.py`), its
scripts (`setup_env.sh`, `fetch_samples.py`, `patch_cpu.py`) and its tests (`goct/tests/`). Our
code never imports `goct`; `goct` may import the shared `vc4k` parser/writer. The old `render.py`
was doing double duty, so it was split: the generic note → `.osu` writer (`Note`,
`notes_to_hitobject_lines`, `replace_hitobjects`, `strip_online_ids`) is now
`src/vc4k/osu_writer.py`, shared by the tokenizer and the GOCT renderer; GOCT token decoding moved
to `goct/render.py`. Run the Stage 0 entry point as `python -m goct.infer` with `PYTHONPATH=src`.

**README.md added.** A short guide covering the environment, fetching the corpus (with the
`HF_ENDPOINT` mirror), the Stage 0 baseline, training, and inference.

## Stage 1 — whole-song training, KV cache, stratified evaluation, Stage 2 validation

**Whole-song training.** `dataset.whole_song_example` builds one sequence per chart (all bars, full
mel, all rows with their true prefix); it became the default in the layout pass below, with
`--crop` for 2-bar windows. Bar-summary pooling is now meter-aware: `Example.bar_slots` carries each bar's mel slots and
`VC4KModel.encode(bar_slots=...)` pools per bar, so meter changes no longer break the summaries.
Positional tables were raised to `max_audio_tokens = max_tokens = 16384`; `generate.py` and
`--eval-only` read the caps back from the checkpoint, so the earlier 4096/8192 checkpoint still
loads. A whole-song overfit test memorises the stream exactly.

**KV cache.** `_DecoderKVCache` keeps exactly the rows the banded mask allows (every preceding
`BAR` plus the most recent `band - 1` rows) and caches the encoder memory once. Per-row decoding is
now linear instead of recomputing the prefix. Tests assert cached == uncached greedy decode for both
a finite band and full attention. `generate.py` runs one pass over the whole chart.

**Stratified evaluation.** `evaluate.counts` and `merge_reports` sum true/false positives and false
negatives per subdivision, so the corpus micro-F1 is no longer dominated by short charts; the
trainer now prints the merged per-subdivision report alongside the mean per-example F1.

**Stage 2 validation.** `tests/test_stage2.py` pins tempo change, meter change (4/4 -> 3/4 and
mid-bar), and triplet placement: beat/time inversion, bar lengths, 1/3-beat positions, grid-cell
round-trips, and the `_roundup` "every timing point starts a bar" convention.

**Summary.** 93 tests pass. Windowed and whole-song generation were smoke-tested; `--eval-only`
loads the old checkpoint after inferring the positional caps from its weights. Remaining pre-server
work is tracked in `docs/SERVER-READINESS.md` (model scale, batching/padding, a block-sparse banded
mask, augmentation/loss weighting, difficulty regressor, environment).

## Layout and environment separated; whole-song made the default

**GOCT is now fully separate.** The Stage 0 files moved from `src/vc4k/goct/` + `scripts/goct/` to a
root-level `goct/` folder: `bridge.py`, `data.py`, `infer.py`, `render.py`, plus `setup_env.sh`,
`fetch_samples.py`, `patch_cpu.py` and its own `tests/`. Our code never imports `goct`; `goct` may
import the shared `vc4k` parser/writer, so it runs as `PYTHONPATH=src python -m goct.infer`.
`pyproject.toml` collects both `tests/` and `goct/tests/`.

**Our own environment.** `scripts/setup_env.sh` builds `.venv` (numpy/scipy/soundfile/librosa/pytest
plus CPU torch); GOCT keeps its isolated `.venv-goct` (`goct/setup_env.sh`). The two Python stacks no
longer share pins.

**Whole-song is the default.** `train_stage1.py` and `generate.py` now process the whole song unless
`--crop` is passed; the flag is now `--crop` (+`--n-bars`) instead of `--whole-song`.

## Audit and first CPU validation pass

**Audit (SERVER-READINESS).** This dev machine has no NVIDIA GPU (`.venv` torch is CPU), but
`huggingface.co` is reachable directly again (200, no mirror needed). Correctness gates: 95 tests;
added the missing banded-vs-full attention equivalence test (max abs diff ~1e-6); KV cache equals
uncached; Stage 2 round-trips pass. Corpus-length audit over 189 sane charts: the longest song is
22,762 encoder tokens at `conv_stride=4` (above the 16,384 positional cap) with a dense encoder
mask of 2.07 GB; the decoder mask peaks at 0.08 GB (4,335 rows). At `conv_stride=8` (the design's
~6 tokens/beat) the encoder max is 11,381 tokens and the mask ~0.52 GB, so the first run uses
stride 8 and `--max-enc-tokens` skips songs that are still too long.

**Trainer upgrades.** New flags: `--conv-stride`, `--max-audio-tokens`, `--max-tokens`,
`--max-enc-tokens`, `--limit`, `--log-every`, `--save-every`, `--val-every`,
`--val-loss-examples`, `--resume`. Per-step total/head/state loss goes to `<out>.log.jsonl`;
checkpoints store model + optimizer + step and `--resume` continues. `generate.py` now restores
`conv_stride` from the checkpoint, and `generate(max_bars=...)` stops at the song's bar count - a
model that has not learned EOS previously ran far past the song and produced minute-long sparse
charts.

**First CPU validation run.** 150-chart subset (87 train / 38 val whole-song examples, 12 skipped
for length), `d_model=160`, 3+3 layers (7.89 M params), `conv_stride=8`, band 16 / enc band 64,
400 steps, lr 5e-4, ~12.5 min on 16 CPU threads. Train loss 13.92 -> 1.26, val loss 14.03 -> 1.84.
Greedy decode on 4 held-out songs: **micro-F1 0.1750** (1500 predicted / 3107 reference; quarter
0.220, 8th 0.064, 16th 0.012). A 33-bar song rendered to 130 notes over 87 s and parsed as valid
4K mania; the `.osz` packaged with transcoded audio. So the whole pipeline trains, decodes within
the song length, and writes playable files - the model is under-trained and still under-predicts,
as expected for 400 CPU steps on 87 songs.

**ConvNeXt-style stem.** The audio stem is now configurable with `--stem-strides` (default
`1,2,2,2`; `4,2,2` is also available): each stride is a `Conv -> GroupNorm -> GELU` block with a
residual where shapes allow. Compared with the old two-conv stem, stacked stride-2 layers give a
larger receptive field (33 vs 9 mel slots at the same total stride 8) and smoother downsampling,
which is the common wav2vec2/ConvNeXt recipe. The legacy two-conv stem is kept when the flag is
empty, so existing checkpoints still load. (The banded-attention work estimated in
`SERVER-READINESS.md` was later implemented; see below.)

**Server note.** Hosts are now listed in `~/.ssh/config` (`Kaichen`, `kc`) but the host key is not
trusted and no CUDA torch is confirmed. Still open for the server run: the GPU path in the CLIs,
batching/accumulation, a larger corpus, server-side mel cache, augmentation/loss weighting.

## Banded attention: real sparse compute (O(T^2) -> O(T*(band+bars)))

**Problem.** The mask functions returned a dense `T x T` tensor and handed it to
`nn.TransformerEncoder` / `nn.TransformerDecoder`. PyTorch still scored every pair and applied
the mask afterwards, so whole-song training stayed `O(T^2)` in both compute and mask memory (the
encoder mask reached ~0.52 GB at the stride-8 corpus max). Only the inference KV cache exploited the
band.

**Design.** `src/vc4k/attention.py` scores only the keys the mask allows: encoder audio queries
attend to a symmetric window plus every summary; summary queries attend to everything; decoder
queries attend to their causal window plus all preceding `BAR` rows (a BAR inside the window is
counted once). `BandedSelfAttention` subclasses `nn.MultiheadAttention`, so parameter names are
unchanged, and it delegates to the standard implementation when handed a tensor mask, which keeps a
`--attention dense` reference path. `BandedEncoderLayer` / `BandedDecoderLayer` and
`EncoderStack` / `DecoderStack` reproduce torch's pre-norm layer math and the `enc.layers.N` /
`dec.layers.N` state-dict keys, so `val_pass.pt` loads strictly and both paths share weights.

**Memory detail.** The first version materialised `(batch, heads, length, window, dim)` window
tensors via `einsum`, which autograd saved, pushing the encoder to 5.6 GB for 8,000 tokens. Local
windows are now accumulated offset by offset through cheap strided views; adds are not retained for
backward, so the encoder dropped to 1.82 GB. `flex_attention` was rejected: it needs
`torch.compile`/dynamo and, without a fused kernel, materialises full scores on this CPU-only stack.

**Consistency check.** Dense and banded outputs agree to ~1e-6 (`tests/test_attention.py`). The
stored `val_pass.pt`, trained under the dense masks, evaluates byte-identically under both paths:
micro-F1 0.1750 (1500 / 3107). A 150-step dense-vs-banded rerun at the same seed and dropout 0
matches step for step (<=5e-4 max, 3e-5 mean absolute loss), and the first steps agree to six
decimals. 102 tests pass.

**Benchmark (CPU, d=160, 4 heads, 3+3 layers).** Encoder, 8,000 audio tokens + 333 summaries:
banded 2.8 s / 1.82 GB vs dense 2.3 s / 1.57 GB. Decoder, 4,335 rows, band 16: banded 0.2 s /
0.61 GB vs dense 0.7 s / 0.64 GB. Dense already uses a fused SDPA kernel on CPU, so the encoder time
win is modest at this length; the structural win is that compute and memory are now
`O(T*(band+bars))` and the dense mask is gone.

**Long-song cap found.** `bar_pos` was an `nn.Embedding(256, d_model)`, so a song over 256 bars
crashed in `encode` (the corpus max is 473). It is now `max_bars` (default 1024) and is read
from the checkpoint on `--eval-only` / `generate`, so old checkpoints still load.
`--max-enc-tokens` can now be relaxed.


## Documentation and code-hygiene pass (server-readiness review)

**Audit.** Reviewed every doc and module against the code. `SERVER-READINESS.md` was rewritten as
the single status/readiness doc (it absorbed `NOTE.md`, now deleted) with a stage-by-stage
done/not-done table and a prioritised path to the server run; the stale non-authoritative
`BRAINSTORM.md` was removed. `ARCHITECTURE.md` was corrected (only self-attention is banded, the
whole-song generator is the default) and its document map no longer points at deleted files;
`README.md` reports the current test count, metrics and doc set; `AGENT-WORKFLOW.md` got the missing
code conventions.

**Refactor.** `src/vc4k/samples.py` now holds the local-sample helpers (`find_charts`, `find_audio`,
`set_key`, `read_difficulty`, `parse_stem_strides`) that `train_stage1.py` and `generate.py` had
copied; they are covered by `tests/test_samples.py`.

**Biggest remaining gap.** Both CLIs are CPU-only: they never move the model to a device and
`train.py` defaults to CPU, so a GPU run is impossible today. That, batching/gradient accumulation,
and the server environment (host key, CUDA torch, corpus and mel cache) are the blockers tracked in
`SERVER-READINESS.md` section 3.

## GPU path and gradient accumulation

**Device support.** Both CLIs were CPU-only: they never moved the model to a device and
`train.py` defaulted to CPU. `train.resolve_device` turns `--device auto` into cuda when available,
and `train_stage1.py` / `generate.py` now move the model and every input tensor to the chosen
device. `--amp` wraps the forward in `torch.autocast` and steps with `GradScaler` on CUDA.

**Gradient accumulation.** `train_steps(accum=N)` now averages N random micro-batches per optimizer
step and reports their mean loss, so the server run can use a padding-free effective batch. The
first cut deliberately stops short of variable-length batching/padding, which stays open.

**Tests.** `resolve_device` pass-through, the reported loss equals the single micro-batch loss, and
`accum=3` keeps one history entry per optimizer step. 109 tests pass; a short CPU smoke run with
`--device cpu --accum 2` trains and checkpoints.

## First GPU training run (A800) and decode diagnostic

**Run.** Job `12939189` on `i64m1tga800u` (node `gpu1-25`, A800-80GB) **COMPLETED** with exit 0
after 4h20m, peak RSS 35 GB. Config: shuffled 5000-chart subset (`--limit 5000 --seed 0`; 4004
train / 987 val whole-song examples, 624 held-out songs, 9 songs over the length guard),
`d_model=256`, 4+4 layers, 17.5 M params, band 16 / enc band 64, ConvNeXt stem `1,2,2,2`,
`--amp --accum 8 --lr 3e-4`, 8000 optimizer steps (64,000 micro-batches = 16 epochs),
`--max-enc-tokens 12288`, dropout 0.1. The mel cache for the same subset was warmed first (job
`12939183`, 57 min).

**Loss.** Train 12.61 -> 1.17, val 13.50 -> 1.47, no NaN. The curve is flat from ~step 1500: the
2,000-step window mean is 1.47 and the 8,000-step window mean 1.28, so sixteen epochs bought 0.19
nats - **the run had converged and more steps would not help.**

**Greedy eval (the trainer's own first 8 validation songs).** micro-F1 **0.1087** (7,826 predicted /
20,133 reference events; mean per-example 0.1355, range 0.03-0.21). Per subdivision: quarter 0.174,
8th 0.125, and **0.0000 for every other subdivision** (16th, 24th, 32nd, 48th, 64th, 96th, 128th,
triplet-8th).

**Diagnostic.** New `scripts/diagnose_stage1.py` rebuilds the *exact* validation split and separates
one-step quality from compounding decode error on those same 8 songs (run on the free `debug`
partition, A40):

| metric | val | train |
|---|---|---|
| teacher-forced head accuracy | 0.787 (BAR .864 / POS .781 / EOS .375) | 0.858 (BAR .854 / POS .859 / EOS .250) |
| true position in top-5, coarse (<= 8th) | 0.991 | 0.995 |
| true position in top-5, fine (16th+) | 0.771 | 0.839 |
| mean P(true position), fine (16th+) | 0.409 | 0.431 |
| state recall / precision (non-none, POS rows) | 0.184 / 0.626 | 0.320 / 0.649 |
| oracle-argmax F1 (true prefix) | **0.1359** | **0.3099** |
| free-running greedy F1 | **0.1087** | **0.1866** |

Decoded events per subdivision: the model emits **only** 8th and quarter rows and **zero** of
everything else, while the reference has 5,018 sixteenths, 1,133 thirty-seconds, 926
triplet-eighths, 490 twenty-fourths and 291 others.

**Reading - both heads collapse to their majority class.** An earlier reading blamed the position
head alone; the split-vs-train measurement shows the loss is dominated by the state head.
1. *State head (biggest lever).* "none" is 61.5% of the per-key entries on POS rows, and the head
   essentially always predicts it: recall **0.18 (val) / 0.32 (train)** at precision 0.63. Even
   given a perfect position skeleton this caps event F1 near 0.29, and it produces the 39%
   under-prediction.
2. *Position head.* The information is present - the true 16th+ position carries mean probability
   0.41 and is in the top-5 for 77% of such rows (84% on train) - but the argmax is never a fine
   position in free-running decode, because the coarse tokens (8th+quarter are 85-94% of rows)
   concentrate the mass. So this is a calibration/decision collapse, not a missing representation.
3. *Compounding decode error* is secondary: oracle 0.136 vs greedy 0.109.
4. *Under-fitting and generalisation* remain real: oracle F1 is 0.31 on train vs 0.14 on val, so the
   model has not even fit the training songs, and EOS is rarely emitted (0.375).

Both collapses are the textbook effect of unweighted cross-entropy under class imbalance. The first
fix is therefore to weight (or focal-calibrate) **both** losses - state first - and only then add
augmentation and capacity.

**Not comparable to the earlier CPU 0.1750.** That came from a 150-chart subset (87 train / 38 val,
4 decoded songs) with a different split, a different seed and `d_model=160`. The A800 run reaches a
lower teacher-forced val loss (1.47 vs 1.84) yet scores lower on this harder, larger, more
representative eval (987 val songs). No apples-to-apples claim is made in either direction.

**Verdict.** The GPU pipeline is proven end to end: device/AMP/accumulation, resumable checkpoints,
JSONL logging, whole-song training, checkpoint reload and greedy eval. The *model* is not usable -
0.109 micro-F1 is far below the GOCT/ISMIR ~0.87 reference and Mapperatorinator. The next change is
to the *loss*, not to the step count or the queue: class-weight (or focal-calibrate) the per-key
state loss first and the position head second, then re-measure before adding augmentation,
capacity or another long A800 allocation. Prototype on the free `debug` slot.

## Loss-weighting ablation: the bottleneck is the decode loop, not the loss

**Hypothesis.** The diagnostic showed both heads collapsing to their majority class (state recall
0.18), so relative inverse-frequency class weights were added (`class_weights` in
`src/vc4k/train.py`; `--state-weighting` / `--head-weighting {none,sqrt,inv}` in the trainer) and
ablated on the free `debug` partition against an identical baseline (`--limit 400 --seed 0`,
d_model 160, 3+3 layers, AMP, accum 4).

**Round 1 (400 steps).** micro-F1 0.160 (none) / 0.200 (sqrt) / 0.017 (aggressive). The apparent win
did not hold: the sqrt gain came from one over-predicting song and the mean per-example F1 actually
fell (0.172 -> 0.118); the aggressive arm collapsed to 5-13 events per song.

**Bug found and fixed.** The aggressive collapse was first blamed on EOS: it occurs once per song,
so inverse-frequency weighting pushed it to the clip (10) and the decoder learned to stop. BAR and
EOS are now pinned to weight 1 and only POS values are weighted.

**Round 2 (1200 steps, EOS fixed).** Worse, not better:

| arm | micro-F1 | mean/example | pred/ref | val loss |
|---|---|---|---|---|
| none | 0.1478 | 0.1578 | 6255/17839 | 1.567 |
| state-only sqrt | 0.0044 | 0.0032 | 725/17839 | 1.624 |
| both sqrt | 0.0106 | 0.0079 | 1758/17839 | 1.696 |

**Why - the useful part.** Diagnosing the checkpoints separates one-step capability from the decode
loop (6 held-out songs):

| | none | state-only | both |
|---|---|---|---|
| state recall (teacher-forced) | 0.184 | **0.497** | **0.520** |
| oracle-argmax F1 (true prefix) | 0.150 | **0.235** | 0.227 |
| oracle 16th F1 | 0.100 | 0.158 | 0.195 |
| free-running greedy F1 | **0.168** | 0.004 | 0.002 |
| head tokens generated vs ref | 62% | 6% | 3% |
| BAR tokens generated vs ref | 100% | 35% | 3% |
| songs ending on EOS | 0/6 | 4/6 | 6/6 |

Weighting *does* fix the majority-class collapse at the one-step level: state recall more than
doubles, oracle F1 rises ~57%, and the fine subdivisions (16th, 24th, 32nd, triplet) finally appear.
But it destroys free-running generation - the model emits EOS after 3-35% of the bars and never
reaches the song length. The baseline never emits EOS at all (0/6) and simply runs to the bar cap.

**Conclusion.** The bottleneck is the **autoregressive decode loop and the EOS/schema contract**, not
the loss balance, so loss weighting is parked. Two concrete consequences:
1. EOS is both poorly learned (0.17 teacher-forced accuracy) and dangerous. The song's bar count is
   known from the audio/timing, so generation should be forced to emit exactly that many bars rather
   than trusting EOS.
2. The state head feeds its own predictions back into the decoder, so one-step quality does not
   survive the loop. Scheduled sampling, or decoding the states in a second pass from the head's
   position sequence, breaks that feedback.

## Fixed-length decoding: EOS was masking the weighted models, and the baseline's real failure is the loop

**Test.** `VC4KModel.generate` gained `min_bars`, which masks the EOS logit until that many bars
have been emitted, so the chart length (known from the audio and timing) no longer depends on a
stopping token the model barely learns. Re-decoding the round-2 checkpoints both ways, 4 held-out
songs:

| checkpoint | EOS allowed | EOS forbidden before n_bars | pred/ref (fixed) |
|---|---|---|---|
| none (baseline) | 0.1671 | 0.1671 | 3783 / 10325 |
| state sqrt | 0.0053 | **0.1253** | 18913 / 10325 |
| both sqrt | 0.0006 | **0.1125** | 23442 / 10325 |

- The baseline is **unchanged** - it never emits EOS (0/4) and already runs to the bar cap, so it was
  only accidentally robust.
- The weighted models are recovered 20-180x by the constraint (state: 16th F1 0.0007 -> 0.1280), which
  confirms that early EOS, not the one-step loss, is what destroyed their free-running decode.
- Yet they still lose to the baseline (0.125 / 0.113 vs 0.167) and **over-predict 1.8-2.3x**:
  weighting bought recall at the cost of precision, and forcing the full length exposes it. Class
  weighting is therefore dropped.

**The baseline's own remaining failure is the loop, not EOS.** Its 16th F1 is 0.0000 under *both*
decoders while its oracle-argmax 16th F1 is 0.1216, and it generates only 66% of the reference rows
(100% of the bars). Even at full length it cannot sustain fine positions once it consumes its own
state predictions. That is the next thing to fix.

**Decision.** Adopt fixed-length decoding (never worse, rescues the weighted arms), drop class
weighting, and attack the state feedback with scheduled sampling or a second-pass state decode.

## Bug fix: the decoder lost column identity (large win)

**Bug.** `forward` and the cached decode path both built the previous row's input as
`state_emb(state_in).sum(dim=2)`. Summing four shared embeddings is permutation-invariant, so
`[tap, none, none, none]` and `[none, none, none, tap]` were identical to the decoder - it could
not see **which column** held the previous note, which is exactly the stream/jack/column information
needed to choose the next ones. Fixed by concatenating the four per-column embeddings and projecting
back to `d_model` (`_state_input` + `state_proj`), in both the teacher-forced and KV-cache paths.
Also dropped bars shorter than one stem token, whose per-bar mean-pool was an empty slice (NaN).

**Re-run.** Same config as the `abl2_none` baseline (limit 400, seed 0, 1200 steps, d_model 160,
3 layers; trainer eval on 8 songs, diagnostic on 4):

| metric | baseline | fixed |
|---|---|---|
| micro-F1 (trainer, 8 songs) | 0.1478 | **0.2048** |
| greedy F1 (diagnostic, 4 songs) | 0.1671 | **0.2420** |
| mean per-example F1 | 0.1578 | 0.1972 |
| oracle-argmax F1 (true prefix) | 0.1715 | 0.2300 |
| state recall / precision | 0.215 / 0.591 | **0.489 / 0.637** |
| non-none cells per row (true 1.72) | 0.63 | **1.32** |
| prob mass on fine POS tokens | 0.370 | 0.364 |
| top-1 exact 16th position | 0.759 | 0.710 |
| free-running 16th events | 0 | 0 |

The fix roughly **doubled state recall** and took the per-row note count from 0.63 to 1.32 against a
true 1.72, so the under-placement was mostly this bug. Difficulty conditioning also became much more
responsive (events/chart at forced difficulty 1/3/5/7: baseline 286/946/946/1490, fixed
472/947/1819/3712).

**Still open: fine positions never appear in free-running decode.** Teacher-forced the model gets the
exact 16th position 71% of the time and puts 0.36 of its position mass on fine slots, yet greedy
generation still emits only quarter and 8th (0 of 2605 reference fine rows). Because the target is
multimodal - one audio admits many valid charts - per-step argmax follows the *marginal* mode (the
coarse grid) even though the conditional given the reference's prefix is fine. That is a **decoding**
problem (sampling / beam), not a head-capacity problem.

## Temperature sampling: greedy argmax was the cause of the fine-note collapse

**Test.** `generate` gained `temperature`, `top_k` and `seed`; sampling applies to both the head and
the per-key states. Sweeping T on the fixed checkpoint (3 held-out songs; reference 2296
events/chart, 32.7% fine):

| T | micro-F1 | events/chart | fine (16th+) | cells/row |
|---|---|---|---|---|
| 0.00 (greedy) | 0.3157 | 1227 | **0.0%** | 1.39 |
| 0.70 | **0.3471** | 1810 | 6.2% | 1.98 |
| 1.00 | 0.2689 | 2116 | **21.8%** | 2.07 |
| 1.30 | 0.1770 | 2565 | **42.3%** | 2.22 |
| *reference* | - | *2296* | *32.7%* | *~1.5* |

**Conclusion.** The decoder was the cause, not the head: greedy emits **0** fine notes while the
model's conditional given the reference prefix puts 0.369 of its position mass on fine slots.
Sampling at T=1.0 emits 21.8% fine and T=1.3 42.3% against a reference of 32.7%. Inference and
evaluation should sample.

**Two secondary findings.**
1. F1 peaks at a *moderate* temperature (0.7), not at the temperature that best matches the
   subdivision mix. Because the metric compares against one reference, higher T produces different
   but plausible notes that count as false positives - so reference-F1 and rhythmic fidelity have
   different optima.
2. The model still under-generates rows at every temperature (880 rows/chart greedy, 1021 at T=1.0,
   vs 1448 reference), a recall gap independent of decoding.
3. Sampling the four column states independently over-produces chords (2.07 cells/row at T=1.0 vs
   ~1.5 reference); sampling the head hot and the states cooler, or sampling the joint pattern,
   should be better.


## Greedy decoding collapses to a deterministic 8-slot template

The rows-per-bar table looked suspiciously uniform, so it was re-measured exactly (all figures below
are the **greedy/argmax** decode, not sampling):

```
rows/bar   reference   generated
      1           7           0
      3           6           0
      5          14           0
      7          12           0
      8          53         473
     11          35           0
     12          41           0
     16          45           0
     20          16           0
    >20          57           0
distinct generated row counts: [8]
mean rows/bar: reference 12.72   generated 8.00
```

**Every one of the 473 generated bars has exactly 8 rows, across four different songs.** The value
is structural: `subdivision_of` is beat-relative while `pos` is bar-relative, so the coarse grid is
4 quarter slots (`pos % 48 == 0`) + 4 eighth slots (`pos % 48 == 24`) = **8 positions per bar**.
Greedy decoding fills all of them in order and then emits BAR - a deterministic coarse-grid template,
independent of the audio. The reference spreads from 1 to >20 rows/bar, so the model is reproducing
neither sparse sections nor dense runs.

Consequences:
- The row "under-generation" is not a stopping decision; it is a fixed template (hence zero variance).
- The apparent 100% BAR agreement is partly an artefact: `max_bars` forces the bar count, so the model
  is not really predicting bar boundaries.
- Any metric computed under greedy measures this template, not the model's content distribution.

Sampling breaks the template: mean rows/bar rises from 8.0 (T=0) to ~9.3 (T=1.0) and ~10.5 (T=1.3),
and fine subdivisions appear (0% -> 21.8% -> 42.3%). **Inference and evaluation should sample by
default; the trainer's built-in eval still uses greedy.**

## Code review before the scale retrain: sampling eval + five defects

A full read of `src/vc4k/` and the scripts, immediately after the sampling conclusion. Evaluation
now samples by default and five correctness defects are fixed; the rest are recorded as open.

### Switched to sampling

- `scripts/train_stage1.py`: `--eval-temperature` (default **1.0**), `--eval-top-k`, `--eval-seed`;
  the report prints its decode settings. Greedy was silently measuring the 8-slot template.
- `scripts/generate.py`: `--temperature` (default **1.0**), `--top-k`, `--seed`. Inference must
  sample; the stale "whole-song decoding is not implemented" docstring is gone.
- `scripts/diagnose_stage1.py`: `--difficulty-sweep` samples at `--sweep-temperature` (default 1.0).

### Fixed

1. **The encoder dropped every bar summary for ~8% of charts.** `encode()` required
   `sum(per-bar counts) <= frames`, but `bar_slots` is the nominal `R * meter` while the crop length
   is `round(end*R) - round(start*R)`, so the two disagree. Two causes: each boundary rounds
   independently (about one mel frame), and - much larger - a **truncated bar**. The convention
   "every uninherited timing point starts a new bar" makes `_roundup` claim a whole new bar for a
   point that lands mid-bar, so the bar before it is shorter than its nominal meter (e.g.
   `1861785_3828048` has a red line at beat 277.999 that claims bar 70, truncating bar 69 from 4
   beats to 2). Measured on the local 189 sane charts: 52 (27.5%) have a bar whose real span differs
   from its nominal meter, 15 of them by a whole slot (which is what the pooling windows and the
   mask use), and for 8 the summary drift exceeds one stem token (worst 576 mel frames = 12 beats).
   Where the drift made `total > frames`, the guard failed and the model fell back to **no summaries
   at all**, deleting the decoder's only global anchor. Fix 4 removes the drift at its root; the
   clip stays as a safety net.
2. **The POS mask used the first bar's meter for the whole song.** `_pick_next` masks
   `HEAD_POS_BASE + R*meter` onwards and both decoders passed the leading bar's meter, so a chart
   that widens mid-song (4/4 -> 7/4) could never reach the last three beats of the wider bar.
   Decoding now tracks the bar being written (`_max_pos_for_bar`). 3/189 local charts (1.6%) change
   meter, 7/189 (3.7%) use a non-4/4 meter somewhere.
3. **`generate(max_steps=...)` could index past `dec_pos`.** `generate.py` caps at
   `n_bars + sum(bar_slots)`, which for a long chart is far beyond `max_tokens=16384`, and a decoder
   that repeats positions can reach the cap before `max_bars` stops it. `generate` now clamps
   `max_steps` to the position table.
4. **`bar_slots` did not partition the audio.** It was the nominal `R * meter_of_bar`, but a
   truncated bar is shorter, so the summary windows drifted (up to 12 beats) and the POS mask
   permitted slots that decode into the next bar (the metric scores by token bar, so those count as
   false positives). `bar_slots` is now `bar_slot_spans`: the very rounded boundaries `crop_mel`
   uses, so the spans sum to the crop length exactly and `max_pos = span` masks POS exactly.
   Supersedes the nominal meter of fix 2 and the clip of fix 1 at the root.

### Left open (modelling, not a crash)

- **EOS is still unlearned.** One EOS against thousands of BAR/POS targets; the head never predicts
  it (EOS->EOS 0%). Complete charts come from the `min_bars`/`max_bars` scaffolding, not from the
  model. A length head or an EOS up-weight is the real fix.
- **Duplicate POS rows are unconstrained.** Nothing forbids emitting the same `(bar, pos)` twice.
  `evaluate.events` collapses them into a set (so the metric hides it) and `generate.py` de-dupes
  notes at render, but they still consume the step budget. A used-position mask is cheap.
- **The length guard still drops long songs.** At `--max-enc-tokens 4096`, 10.6% of local charts are
  skipped; banded attention makes them cheap, so raise the default for the retrain.

### Re-verified sound

- Banded self-attention equals the dense tensor mask to float rounding (worst 1e-6) with bar
  summaries and BAR rows present, at encoder bands 0-64 and decoder bands 1-16.
- Cached and uncached decode return identical streams; tokenizer round-trips and the subdivision
  metric stay pinned by tests.
- `bar_slots` now sums to the crop length exactly on all 189 local charts (worst gap 0), so the
  summary clip of fix 1 is unreachable in practice.
- End-to-end smoke on CPU (40 charts, 40 steps, d32/l1): training, sampled eval, and a whole-song
  `generate.py` render all complete, including the previously misaligned `1861785_3828048`.
  **122 tests pass.**

## Removing EOS: fixed-length decoding with a closing BAR

**Decision.** The head no longer has an EOS token. `HEAD_BAR = 0`, `HEAD_POS_BASE = 1` (vocab 769
at `max_pos = 768`). The chart length is the bar count, known at evaluation (the reference) and
bounded at generation (the song).

**The last bar needs a terminator.** A first cut simply dropped EOS and stopped after `bars` content
bars. That fails: nothing ends the *final* bar, so a memorised stream `[BAR, POS0, POS24, BAR, POS0]`
decoded as `[..., POS0, POS24]` - the model kept adding notes. The training target now ends with a
**closing BAR**, the model learns to emit it, and `generate` appends it and stops, so a decode of
`bars` content bars yields `bars + 1` BARs with the last one empty. `evaluate.events` and
`decode_notes` ignore BAR rows, so the terminator is invisible downstream.

**Fixed-length decode.**

- `generate(..., bars=N)` replaces `max_bars`/`min_bars`; `forbid_eos` and `--eval-fixed-length` are
  gone (fixed length is now the only mode).
- Each bar's POS mask is the bar's real slot span, and a **used-position mask** forbids repeating a
  slot inside a bar. Every bar is therefore capped at its span, so the decode always reaches the
  closing BAR and terminates.
- `max_steps` defaults to `sum(bar_slots) + bars + 8` (every slot at most once, one BAR per bar) and
  is clamped to the `dec_pos` table.

**Consequences.**

- Trailing/empty bars are free in both the metric and the renderer, so decoding the song's bar count
  over the chart's costs ~3-5% more bars (median 3, p90 12 on the local corpus).
- The length is still **external**: the model predicts neither where a chart ends nor how long it is.
  A length head is the natural successor; until then generation decodes the song and leans on the
  empty tail.
- Duplicate POS rows are now impossible, which was an open modelling item.
- Old checkpoints no longer load (`head_vocab` 770 -> 769 and every POS id shifts by one); the
  retrain starts from scratch.

**Validation.** Tests rewritten (`test_generate_stops_at_the_bar_count`,
`test_pick_next_masks_positions_already_used_in_the_bar`, the `crop_tokens`/tokenizer/dataset/evaluate
updates); **122 pass**. A CPU smoke (40 charts, 40 steps, d32/l1) trains, samples an F1 of 0.116
(0.083 under the old schema at the same scale), and renders a whole song: 41 BARs for 40 content
bars, 250 notes.

**Debug-queue run** (job `12959517`, A40, 1200 steps, limit 400, d160/3 layers - the `abl3_fix`
config). Train 10.54 -> 1.36, val 11.64 -> 1.47. Sampled eval (8 songs, T=1.0) micro-F1 **0.2142**,
pred 15523/ref 17839; quarter 0.3153, 8th 0.2269, 16th 0.1195, 32nd 0.0043. The diagnostic gives
state recall **0.544** (was 0.215 pre-column-fix, 0.489 in `abl3_fix`), structural confusion
BAR->BAR 86.4% / POS->POS 97.6%, and 66% of the reference head tokens with exactly 100% of the BARs.
Greedy still favours 8 rows/bar (mean 8.39 vs reference 13.16) but is no longer a single value
([6..18]), and sampling reaches the reference fine mix (28.4% vs 32.7%) at the known F1 cost
(0.42 -> 0.31). Difficulty conditioning is strong (440/1161/2773/3503 events at 1/3/5/7). The
remaining gap is row/16th recall, not the schema.

## Formal run (job 12959772) and the honest evaluation

**Config.** EOS-less schema on every chart with a cached mel (7,702 train / 1,906 val, 9,608
examples, 993 held-out songs) for 20,000 steps, d256/4L, amp/accum 8, lr 3e-4, max-enc 12,288.
COMPLETED in 10:38:52, MaxRSS 66.2 GB (inside the 120 GB reservation). val loss 10.9008 -> 0.8748,
flat from ~step 17,000.

**A methodology bug made the built-in number too good.** The run passed no `--limit`, so examples
are visited in **sorted** order; the first 12 val charts are only **2 songs** (`1002446` x5,
`1005234` x7), not 12. The trainer reported micro-F1 **0.4490**, which is a 2-song number. A shuffle
gives 11 distinct songs. The pilot shuffled (`--limit 5000 --seed 0`), so its 0.1087 was never
comparable to this. Fix: `--limit 16400 --seed 0` shuffles while keeping every chart.

**Clean re-eval** (6 diverse songs, 61-159 bars, `--limit 16400 --seed 0`): greedy micro-F1
**0.2878**, sampled (T=1.0) **0.2291** - ~2.6x the pilot. tf acc 0.8288; position top-1 fine 0.7887 /
16th 0.8425, top-5 fine 0.9826; state recall 0.6791 / precision 0.7163 (3.2x the pilot's 0.215);
BAR->BAR 84.9%, POS->POS 99.5%, POS->BAR 0.47%; rows/bar 10.63 vs 14.21; head tokens 77% of
reference with 100% of the BARs.

**Two results reverse earlier conclusions.**

1. **Greedy is no longer a template.** It emits 20.3% fine (was 0.0% on the under-trained model), so
   the "evaluation must sample" rule was an artefact of the collapse, not of the task. Sampling now
   *loses* reference-F1 (0.2878 -> 0.2291) by over-predicting (2,801 vs 2,559 events/chart) while
   matching the fine mix (39.4% vs 39.3%). The F1 optimum is a moderate temperature; sampling stays
   the right *generation* default.
2. **The remaining screen is one-step, not the decode.** Oracle-argmax F1 is 0.3125 with 24th/32nd/
   triplets at 0.114/0.101/0.081, but the decoded F1 for those three is ~0 and the decode emits only
   75-77% of the reference rows. The finest subdivisions are present in the conditional and lost in
   the loop - the same shape as the original collapse, now confined to the tail of the distribution.

**Remaining levers, in order.** (1) row/16th recall (75-77%); (2) 24th/32nd/triplet decode;
(3) BAR->POS 15% "fails to advance"; (4) capacity/data, since val loss is flat and more steps are
worthless.





## Post-showcase review: decode legality and the training window (2026-10-10)

Six .osz from the formal checkpoint were auditioned. Playing them surfaced two **implementation**
defects that the aggregate F1 could not see, plus a conditioning problem. Measurements below are
local CPU decodes of `formal.pt` (greedy reproduces the server exactly: 1219/1324/901 notes).

**Defect 1 - the decode could emit illegal keys, and did.** `_pick_next` sampled the four per-key
states independently with no mask, so a TAP could land inside an open hold on the same column, and
POS rows were free to run backwards within a bar (which let a hold head be followed by an earlier
tail). Measured on the rendered charts: `1211012_T1` had **37** such overlaps and `1089835_T1` had
**4** - overlapping objects osu autoplay misses. Fix: `_pick_next` now takes `last_pos` and
`open_holds`, forbids positions at or before the last row of the bar, forbids TAP/HOLD_HEAD on a
key that is holding, and forbids HOLD_BODY/HOLD_TAIL on a key that is not; `decode_notes` drops a
tap inside an open hold defensively. **Greedy output is byte-identical before and after** - the
masks only remove what the model should never have emitted.

**Defect 2 - training and inference spanned different audio.** `whole_song_example` ran from
`first_bar_of` to `max(by_bar)`, the last bar *holding a note*, while `generate.py` ran to the last
bar of the *audio*. Trailing bars - usually digital silence after the outro - were outside the
training distribution, so the model filled them with notes: `1211012_T0` is a flat 4.8 notes/s
through 14 s of -99 dB silence. Fix: `whole_song_example` now extends to the audio end (with an
optional `last_bar` override), teaching the empty-bar and closing-BAR pattern. Takes effect on the
next training run.

**Defect 3 (found while verifying 1) - microscopic holds.** With illegal taps masked, the model
ended up closing holds on the next grid row: 62% of `1062298_T1`'s holds were 44 ms. `decode_notes`
now demotes a hold shorter than `MIN_HOLD_MS = 50` to a tap at its head.

**Direct measurement contradicts the previous 'greedy is no longer a template' note.** Greedy over
four songs: **100%** of notes on the 16th grid, and per song only `pos=0` (1005234: 428 notes,
IOI 556 ms; 1026168: 500, IOI 333 ms), `{0,24}` (1062298) or mostly `{0,24,36}` (1178017). Fine
(16th+) is 0/0/19/0% -> **6.1% mean vs 19.6% human**, and greedy under-generates badly (428/500/890
vs 3703/1759/2356). The earlier 20.3% was a 6-song average; per song the collapse is still there.
The formal run passed **no `--head-weighting`/`--state-weighting`**, so both heads trained
unweighted on a position mix of quarter 52% / 8th 28% / 16th 15% / rest ~5%.

**Density is decoupled from the music.** Per-second note count vs audio-RMS correlation: human
0.712/0.577/0.683, sampled generation 0.007/-0.143/0.471, greedy 0.155/-0.267/0.169. Replacing the
audio with pure silence changes 65-80% of notes (real-vs-silence F1 0.35 sampled, 0.22 greedy) and
can drop a chart to 87 notes, so audio is used - it is just a weak modifier next to the difficulty
scalar, which alone moves output from 405 to 3895 notes at difficulty 1->8. Notes landing in
digitally-silent seconds: generated 13-120, human **0**.

**Also fixed.** `whole_song_example` bar-count test updated; new tests for the legality mask, the
state mask, the micro-hold demotion and the audio-span window. 126 pass.

# Plan — v3: RoPE, deeper stack, wide cross-attention

Branch `v3-context`, baseline tag `v0.5-formal5-ft1500` (`ft_f5_step001500.pt`).

Status: **implemented; debug-verified; formal training submitted.**

- 2026-10-19 debug job `13191987` (A800, 16 steps, 24 charts): 13,688,692 parameters, warm start
  loaded 153 tensors / 60 new / 2 skipped, training loss 1.17 → 0.82, val 1.12, peak CUDA memory
  1.7 GiB, no `enc_pos`/`dec_pos` in the checkpoint, cached decode == uncached, and a short
  generation wrote 138 notes plus an `.osz`.
- Formal job `13192201` (A800, 10,000 steps, 24 h) submitted after the debug passed.

## 1. Why

The v2/ft1500 model is competitive on some songs (blind 2-2 vs Mapperatorinator and human) but
unstable on a few. Three measured causes, none of them capacity:

| symptom | measurement | cause |
|---|---|---|
| d=7 chart locks one hand for 27 beats | decoder cross-attention is `±32` audio tokens ≈ **±2.5 s**; the run is ~12.5 s | the decoder never queries the part of the encoder memory that contains the section |
| d=7 density is unstable (rows/bar sd 8.2 vs 2.5) | same | no section-level view |
| difficulty outliers ±2★, sd 0.81 | `rate=1.0, knee=4` leaves **0.4%** of sampling mass above d=6 | high-d is data-starved by our own sampler |
| 8.4M of 18.4M parameters are position tables | `enc_pos` 4.19M + `dec_pos` 4.19M | absolute learned positions, no length generalisation |

The encoder already has the range: 4 banded layers at band 64 give a ±256-token radius ≈ ±20 s.
The bottleneck is the *decoder's cross-attention window*, and the data recipe.

## 2. Changes

### 2.1 RoPE instead of absolute position tables

- Add rotary position embeddings to **self-attention only** (encoder and decoder self-attn).
- Drop `enc_pos` and `dec_pos` entirely. Keep `bar_pos`, `dec_bar_pos`, `dec_inbar_pos`
  (absolute musical coordinates, 0.26M each) and all existing token/state embeddings.
- Cross-attention is **not** rotated: its window is already anchored per query by
  `_band_centers` (absolute bar/in-bar → audio token), so the query carries its absolute place.
- Applied inside `BandedSelfAttention._banded` (and the v2 KV-cache step) on q and k, using the
  absolute row index as the rotation position. RoPE therefore needs no mask or parameter change.

Effect: 18.4M → **10.0M** parameters at depth 4; no 16,384-token cap; relative distances at any
position. The only context-dependent parameter block disappears.

### 2.2 Depth 4 → 6 (encoder and decoder)

Each banded layer adds one band to the receptive field, so depth is the context lever that does not
need summary tokens:

| path | now (4 layers) | v3 (6 layers) |
|---|---|---|
| encoder self (radius) | 64 × 4 = ±256 tok ≈ ±20 s | 64 × 6 = ±384 tok ≈ ±30 s |
| decoder self (radius) | 16 × 4 = ±64 rows ≈ 5 bars | 16 × 6 = ±96 rows ≈ 8 bars |
| **cross (not stacked)** | **±32 tok ≈ ±2.5 s** | **±128 tok ≈ ±9.8 s** |

Cost: 1.84M params per encoder+decoder layer pair at d=256.

### 2.3 Cross band 32 → 128

This is the only band that had to change. `enc_band=64` and decoder `band=16` are already wide
enough once depth is 6, because they stack. At 130 BPM the audio token rate is
`0.1 × BPM = 13 tok/s`; 128 tokens ≈ 9.8 s, and at 180 BPM still ≈ 7.1 s — enough to cover the
12.5 s one-hand run that motivated the change.

### 2.4 Data and difficulty conditioning

- `top_n` off: train on the full 16,400-chart corpus instead of the playcount top-10,000.
- `difficulty_reweight_rate 1.0 → 0.3`, `knee 4.0 → 5.0`. At rate 0.3 the d≥6 share rises from
  0.4% to ~2.0% of sampling mass while still damping the hard tail.
- `min_notes`, timing and collision filters stay: they are correctness, not selection bias.
- The four >16k-token marathon maps stay excluded; irrelevant to the failure modes.
- **The 30-song evaluation set is held out explicitly** (`--exclude-sets`). Dropping `top_n`
  changes the number of beatmapsets, which shifts the `index % 5 == 4` validation split; without
  an explicit exclusion some evaluation songs would leak into training. `diagnose_stage1.py`
  takes the same flag so its split mirrors the trainer.

### 2.5 Not changed (deliberately)

- No summary tokens (removed earlier; depth replaces them).
- `align_weight = 0.0`. Any alignment prior is a "look only at the current row's audio" loss and
  would suppress exactly the far attention this run is trying to grow.
- No inference-side selection/constraints; this is a model change, not a post-process.
- No style conditioning, no teacher distillation, no inference temperature change (T=1.0).
- Joint 5^4 state head, no align loss, same tokenizer, same `R=48` grid.

## 3. Warm start from formal5

The new model cannot load a v2 checkpoint directly (no position tables, 6 layers instead of 4).
Procedure in `--init-from`:

1. Load every key whose name *and* shape match: stem, `enc.layers.0..3`, `dec.layers.0..3`,
   `head_emb`, `state_emb`, `state_proj`, `bar_pos`, `dec_bar_pos`, `dec_inbar_pos`, `diff`,
   output heads.
2. Skip `enc_pos.*` / `dec_pos.*` (absent in v3) and the new layers `4..5`.
3. Initialise the two new layers as **identity**: zero `self_attn.out_proj` and `linear2` (both
   encoder and decoder copies), so at step 0 the network equals the 4-layer function plus two
   residual pass-throughs.
4. Fresh optimizer, step 0. Log loaded/skipped counts.

This is not a true warm start for geometry (RoPE has to be learned), but it keeps the stem, the
token/state embeddings and the first four layers, which is where most of the training time went.

## 4. Run configuration (`configs/v3.toml`)

```toml
model_version = "v2"
rope = true                     # new
d_model = 256
layers = 6
cross_band = 128
band = 16
enc_band = 64
conv_stride = 8
stem_strides = "1,2,2,2"
dropout = 0.1

init_from = "data/vc4k/out/ft_f5_step001500.pt"
steps = 10000
lr = 2.0e-4
accum = 8
amp = true

top_n = 0                       # 0 = no popularity filter (all 16,400)
limit = 16400
exclude_sets = "1072867,1128596,...,928232"   # the 30-song external evaluation set
difficulty_reweight_rate = 0.3
difficulty_reweight_knee = 5.0
align_weight = 0.0
snapshot_every = 500
val_every = 500
```

Expected: **~13.7M parameters** (10.0M core + 2 extra layer pairs at 1.84M) vs Mapperatorinator's
~219M — 16× smaller — with ±9.8 s of cross-attention context instead of ±2.5 s.

### Steps

10,000, not 15,000. Rationale: formal5 converged from scratch in 15k; ft1500 showed the model
adapts in 1.5k; but v3 changes geometry (RoPE), adds two layers, widens cross-attention 4× and
shifts the data distribution, so it needs more than a fine-tune and less than a scratch run.
Gate on validation: stop early if val has not improved for 2,000 steps. Keep every 500-step
snapshot so the best point can be selected after the fact.

## 5. Acceptance gates

Evaluate on the existing 30-song held-out set at difficulty-matched targets, plus a d-sweep on
Shoujo A:

1. **No regression:** mean star-rating error not worse than v2 (currently +0.20 mean, 0.81 sd) and
   blind mean rank not worse than 2.50.
2. **One-hand lock:** longest one-hand-only run ≤ 8 beats on every evaluation song (v2 has three
   songs above 8, and 27.3 on the Shoujo A d=7 chart).
3. **Section consistency:** rows/bar standard deviation closer to the human reference (currently
   8.2 vs 2.5 on Shoujo A d=7).
4. **Attention distance:** `probe_attention.py` shows non-trivial mass beyond ±32 tokens in the
   cross-attention; if it is center-only, the widened band is not being used and the run fails the
   design even if the notes look better.
5. **No collapse:** hold fraction, jack fraction and rows/bar inside the human interquartile range
   on the matched-difficulty set.

## 6. Risks

| risk | mitigation |
|---|---|
| RoPE relearning costs more than the 10k budget | snapshots every 500; val early-stop; the 4-layer weights carry most of the function |
| New layers perturb the output at init | identity init (zero `out_proj`/`linear2`) |
| Wider cross-attention is ignored (center-only) | probe gate; if needed, a *training* augmentation that masks the centre, never an alignment loss |
| Flattening the reweight reintroduces hard-tail patterns in low-d charts | rate 0.3 (not 0) and the joint head already fixed chord/jack over-production; gate 5 checks it |
| Full corpus makes an epoch slower | same step count, random sampling, unchanged accum |
| 6 layers + band 128 exceed the debug budget | debug job uses 4 bars / 16 tokens and 20 steps; formal job monitors step time against formal5 |

## 7. Files

- `src/vc4k/attention.py` — `apply_rotary`, `rope` flag on `BandedSelfAttention`.
- `src/vc4k/model.py` — `rope` flag on `VC4KModel`, skip position tables, `warm_start_state`.
- `src/vc4k/v2/model.py` — pass `rope`, rotate in the KV-cache step, drop `dec_pos` cap.
- `src/vc4k/train.py` — `build_model(rope=...) `.
- `scripts/train_stage1.py` — `--rope`, warm-start loader, eval-only path without position tables.
- `scripts/generate.py`, `scripts/diagnose_stage1.py`, `scripts/probe_attention.py`,
  `scripts/onset_compare.py` — read shapes from the checkpoint config, not from `enc_pos`.
- `configs/v3.toml`, `scripts/hpc/v3.sbatch`.
- `tests/test_v2.py` (RoPE equivalence, cached vs uncached), `tests/test_train.py` (warm start).

## 8. Test plan before any cluster job

1. `pytest -q` — all existing tests, including dense-vs-banded and cache-vs-uncached.
2. New: RoPE is position-relative — shifting both q and k by the same offset leaves the logits
   unchanged; cached decode equals uncached decode with RoPE.
3. New: warm start loads exactly the expected tensors and the two new layers are identity at
   init (forward of a 4-layer-equivalent input matches).
4. Overfit one song for 50 steps with the v3 config on CPU: loss must fall.
5. Debug A40 job: 20 steps, batch of real cached songs, print step time, peak memory, and sample a
   short chart; confirm no NaN and the .osu opens.

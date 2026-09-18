# Pre-server readiness checklist

> Stage 1 is a working CPU pipeline. This is the gap between it and a long training run on the
> server that we can trust. `[x]` items are implemented; the audit + first CPU validation pass
> filled in the logging/resume, length-guard and attention-equivalence gaps.

## A. Model scale

- [x] First-run config chosen (CPU validation): `d_model=160`, `nhead=4`, 3+3 layers, dropout 0.1,
      `conv_stride=8`, band 16 / enc band 64 (7.89 M params). GOCT used 3+3, hidden 256, 8 heads
      (8.89 M); scale up (hidden 256-384, 6+6) for the server run.
- [x] Overfit-one-song gate passed (whole-song and crop variants).
- [ ] Decide decoder band `B` and encoder band; local receptive field is about `L*B` rows
      (`ARCHITECTURE.md` section 11.1).

## B. Whole-song training (supersedes 2-bar crops)

- [x] Raise the positional tables: `max_audio_tokens` and `max_tokens` now default to 16384 (were
      4096 / 8192). Old checkpoints still load because the caps are read back from the weights.
- [x] Whole-song example builder (`dataset.whole_song_example`); whole-song is the default, `--crop` for windows.
- [x] Meter-aware bar-summary pooling (`Example.bar_slots`, `VC4KModel.encode(bar_slots=...)`).
- [x] ConvNeXt-style stem implemented (`--stem-strides`, e.g. `1,2,2,2` / `4,2,2`); legacy two-conv stem kept for old checkpoints.
- [ ] Batching: batch 1 + gradient accumulation or length bucketing; variable-length padding with
      a per-example mask. Training is still batch 1 with no padding.
- [x] Length guard: `--max-enc-tokens` skips whole songs whose encoder length would blow up the
      dense mask; corpus max is 22,762 encoder tokens at stride 4 (11,381 at stride 8).
- [ ] Mask memory: `banded_causal_mask` / `encoder_mask_with_summaries` materialise `T x T` masks.
      At stride 8 the encoder mask peaks ~0.52 GB and the decoder mask ~0.08 GB on this corpus,
      which fits a GPU; a block/flex-attention mask is still the fix for longer songs.
- [x] Whole-song training step verified on real-length charts (first CPU validation pass).

## C. Data

- [ ] Decide corpus size (how many songs / shards) and check fetch time and disk.
- [ ] Keep the filters: mania 4K, >= 50 notes, sane timing, zero key+slot collisions.
- [ ] Augmentation: mirror symmetry x4 (planned, not implemented).
- [ ] Class imbalance: subdivision weights (ITGPT: downbeat/16th x2, triplet x1.5, other x0.5).
- [ ] Label smoothing 0.02 (planned, not implemented).
- [ ] Balance the difficulty distribution; sparse low-difficulty charts are a known failure mode.

## D. Training config and ops

- [ ] lr / optimizer / epochs / warmup; start from GOCT (lr 2e-4, bs 32, 10 epochs) and tune.
- [x] Checkpoint cadence and resume (`--save-every`, `--resume`; optimizer state saved).
- [x] Validation cadence on a fixed split, deterministic seed (`--val-every`, `--val-loss-examples`).
- [x] Logging: per-step total/head/state loss to JSONL (`--log-every`); TensorBoard/W&B later.

## E. Inference

- [x] KV cache (rolling band + persistent bar summaries) for a single pass.
- [x] Mask `POS` by the current bar meter at every step.
- [x] Hold head/tail repair rules.
- [x] Whole-song generation (no window loop) by default; `--crop` for windows.
- [x] `.osz` packaging with audio transcode.

## F. Evaluation

- [x] Per-subdivision aggregated micro-F1 (`evaluate.merge_reports`, counts per subdivision).
- [ ] Difficulty regressor for conditioning fidelity.
- [ ] Hold-length and density statistics.
- [ ] Compare against Stage 0 GOCT and against Mapperatorinator.

## G. Stage 2 validation

- [x] Tempo change, meter change, triplets: round-trip tests and fixes (`tests/test_stage2.py`).
- [x] Partial / odd bars from the `_roundup` bar convention are documented and round-trip.

## H. Environment

- [ ] GPU + CUDA torch on the training server (this dev machine has no NVIDIA GPU; `.venv` is CPU).
- [x] HF access confirmed from the dev machine (`huggingface.co` returns 200 directly again).
- [ ] Confirm HF access from the training server (add its host to `~/.ssh`).
- [ ] Data licensing (osu-terms) and storage estimate.
- [ ] Regenerate the mel cache on the server (do not ship `.npy` files).

## I. Correctness gates (must pass before the long run)

- [x] Overfit-one-song (crop and whole-song variants).
- [x] Tokenizer round-trip on tempo / meter / triplet charts.
- [x] Banded attention equals the dense mask / full attention (`tests/test_attention.py`,
      `test_banded_attention_matches_full_attention_output`; max abs diff ~1e-6).
- [x] A checkpoint trained with the dense masks evaluates **byte-identically** under banded
      attention (micro-F1 0.1750, 1500 predicted / 3107 reference).
- [x] KV-cache greedy decode equals uncached greedy decode (banded and full attention).
- [x] Full test suite green (102 tests).

## J. Banded attention (implemented)

Self-attention is now genuinely sparse. `src/vc4k/attention.py` scores only the keys the mask
allows instead of building the full `T x T` matrix and masking it:

- encoder audio query -> a symmetric window of audio keys plus every per-bar summary;
- encoder summary query -> every key;
- decoder query -> its causal window plus every preceding `BAR` row (a BAR inside the window is
  scored once, in the window).

`BandedSelfAttention` subclasses `nn.MultiheadAttention` (same parameter names) and delegates
to the standard path for a tensor mask, so `--attention dense` is a reference.
`BandedEncoderLayer` / `BandedDecoderLayer` and their stacks keep the `enc.layers.N` /
`dec.layers.N` state-dict keys, so `val_pass.pt` still loads. Local windows are accumulated
offset by offset, so no `(batch, heads, length, window, dim)` activation is saved for backward.

**Why not `flex_attention`.** `torch.nn.attention.flex_attention` needs `torch.compile`/dynamo
and, without a fused kernel, materialises the full score matrix; it fails on this CPU-only dev
stack, and the decoder's data-dependent `BAR` mask is awkward for a `BlockMask`. The manual
path works on CPU and GPU with no prototype dependency.

**Measured (CPU, d=160, 4 heads, 3+3 layers).** Encoder at 8,000 audio tokens + 333 summaries:
banded 2.8 s / 1.82 GB vs dense 2.3 s / 1.57 GB. Decoder at 4,335 rows, band 16: banded 0.2 s /
0.61 GB vs dense 0.7 s / 0.64 GB. The encoder is not yet faster here because the dense path already
uses a fused SDPA kernel on CPU and the offset loop has Python overhead; the win is asymptotic -
compute and memory are `O(T*(band+bars))` rather than `O(T^2)`, and the ~0.52 GB dense mask at
the corpus max is never materialised. On GPU the ~10x fewer attention FLOPs should show up more.

**Consistency.** Re-evaluating `val_pass.pt` under dense and banded gives byte-identical output
(micro-F1 0.1750). A 150-step dense-vs-banded rerun (same seed, dropout 0) matches step for step to
<=5e-4 max / 3e-5 mean absolute loss.

**New cap found and fixed.** The encoder's `bar_pos` table was fixed at 256 bars, so a song with
more than 256 bars crashed before the dense mask did. It is now `max_bars` (default 1024; corpus
max is 473) and inferred from the checkpoint on `--eval-only` / `generate`.

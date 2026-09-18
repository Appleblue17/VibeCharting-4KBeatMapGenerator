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
- [x] Banded mask equals full attention (`test_banded_attention_matches_full_attention_output`,
      max abs diff ~1e-6).
- [x] KV-cache greedy decode equals uncached greedy decode (banded and full attention).
- [x] Full test suite green (98 tests).

## J. Banded attention implementation (open)

The band is currently a **dense `T x T` mask**, so training compute and memory still scale `O(T^2)`;
only the inference KV cache exploits the sparsity. Estimated work to fix it:

- `torch.nn.attention.flex_attention` + `BlockMask`: encoder mask_mod `abs(q-k)<=B or q is a
  summary or k is a summary`, decoder mask_mod `k<=q and (q-k<B or is_bar[k])`. Needs a custom
  attention/decoder layer (we already project Q/K/V by hand for the cache), a dense fallback for
  CPU/old torch, and a flex-aware KV path. ~150-250 lines + tests, ~1-2 focused days; main risks are
  CPU support and keeping the KV cache equivalent.
- Manual local attention (gather the band's K/V windows, `scaled_dot_product_attention`): similar
  effort, more code, no prototype dependency.

Payoff: the encoder mask drops from ~2 GB to a few KB `BlockMask` and compute from `O(T^2)` to
`O(T*B)`, so `--max-enc-tokens` can be relaxed or removed.

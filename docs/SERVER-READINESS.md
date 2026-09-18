# Pre-server readiness checklist

> Stage 1 is a working CPU pipeline. This is the gap between it and a long training run on the
> server that we can trust. `[x]` items landed in the whole-song/KV-cache pass.

## A. Model scale

- [ ] Choose `d_model` / `nhead` / `enc_layers` / `dec_layers` / dropout. GOCT used 3+3, hidden
      256, 8 heads (8.89 M); the current CPU config is `d_model=96`, 2+2 (1.96 M).
- [ ] Re-run the overfit-one-song gate at the chosen scale before the full run.
- [ ] Decide decoder band `B` and encoder band; local receptive field is about `L*B` rows
      (`ARCHITECTURE.md` section 11.1).

## B. Whole-song training (supersedes 2-bar crops)

- [x] Raise the positional tables: `max_audio_tokens` and `max_tokens` now default to 16384 (were
      4096 / 8192). Old checkpoints still load because the caps are read back from the weights.
- [x] Whole-song example builder (`dataset.whole_song_example`); whole-song is the default, `--crop` for windows.
- [x] Meter-aware bar-summary pooling (`Example.bar_slots`, `VC4KModel.encode(bar_slots=...)`).
- [ ] Batching: batch 1 + gradient accumulation or length bucketing; variable-length padding with
      a per-example mask. Training is still batch 1 with no padding.
- [ ] Mask memory: `banded_causal_mask` materialises a `T x T` mask per forward. At 10 k rows that
      is ~100 M entries per layer; a block/flex-attention banded mask is needed for long songs.
- [ ] Verify a full whole-song training step on a real-length chart fits in server memory.

## C. Data

- [ ] Decide corpus size (how many songs / shards) and check fetch time and disk.
- [ ] Keep the filters: mania 4K, >= 50 notes, sane timing, zero key+slot collisions.
- [ ] Augmentation: mirror symmetry x4 (planned, not implemented).
- [ ] Class imbalance: subdivision weights (ITGPT: downbeat/16th x2, triplet x1.5, other x0.5).
- [ ] Label smoothing 0.02 (planned, not implemented).
- [ ] Balance the difficulty distribution; sparse low-difficulty charts are a known failure mode.

## D. Training config and ops

- [ ] lr / optimizer / epochs / warmup; start from GOCT (lr 2e-4, bs 32, 10 epochs) and tune.
- [ ] Checkpoint cadence and resume.
- [ ] Validation cadence on a fixed split; deterministic seed.
- [ ] Logging: loss per head, LR, grad norm, throughput; TensorBoard or W&B.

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

- [ ] GPU + CUDA torch; pin versions in a Dockerfile or requirements file.
- [ ] HF access from the server (endpoint/mirror, token if gated).
- [ ] Data licensing (osu-terms) and storage estimate.
- [ ] Regenerate the mel cache on the server (do not ship `.npy` files).

## I. Correctness gates (must pass before the long run)

- [x] Overfit-one-song (crop and whole-song variants).
- [x] Tokenizer round-trip on tempo / meter / triplet charts.
- [ ] Banded mask equals full attention on a tiny input (mask allowed-set is unit-tested; an
      output-equivalence test is still missing).
- [x] KV-cache greedy decode equals uncached greedy decode (banded and full attention).
- [x] Full test suite green (93 tests).

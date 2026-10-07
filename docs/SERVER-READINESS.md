# Status and server readiness

> Single source of truth for what is done and what must happen before a long training run on the
> server. Design decisions live in `ARCHITECTURE.md`; the running history is in
> `DEVELOPMENT-LOG.md`; the authoritative tokenizer spec is `LITERATURE-REVIEW.md` section 7.

## 1. Where we are

Stage 0 (GOCT baseline) is reproduced. Stage 1 is a correct, end-to-end **CPU** pipeline that is
under-trained - a working pipeline, not a usable model.

First whole-song validation pass (150-chart subset: 87 train / 38 val examples, 12 skipped for
length; `d_model=160`, 3+3 layers, 7.89 M params, `conv_stride=8`, band 16 / enc 64, 400 steps,
lr 5e-4): train loss 13.92 -> 1.26, val 14.03 -> 1.84, greedy **micro-F1 0.1750** (quarter 0.220,
8th 0.064, 16th 0.012). A rendered 33-bar chart parses as valid 4K mania. An earlier 3000-step
2-bar-crop run reached micro-F1 0.2268. **106 tests pass.**

## 2. Stage-by-stage

| Stage | Scope | State |
|---|---|---|
| 0 | GOCT baseline reproduced on CPU (onset-F1 ~0.87) | **done** |
| 1 | Our tokenizer + audio front-end + model + training + inference | **pipeline done; under-scale** |
| 2 | Musical position: tempo / meter change + triplets | **done** (folded into the Stage 1 schema) |
| 3 | Difficulty fidelity + sparse-chart handling | **not started** |
| 4 | Style control | **not started** |
| 5 | Polyrhythm, long-form consistency, playability | **not started** |

### Stage 1 - done

- **Tokenizer** (`tokenizer.py`): bar-relative grid, `R = 48` positions/beat, `{BAR, POS, EOS}`
  head plus 4 per-key state heads; round-trips tempo/meter/triplet charts.
- **Audio** (`audio.py`): beat-aligned log-Mel, GOCT-exact; `load_mono` falls back to ffmpeg.
- **Dataset** (`dataset.py`): whole-song and fixed-bar examples, meter-aware `bar_slots`,
  sane-timing filter.
- **Model** (`model.py`, `attention.py`): configurable ConvNeXt-style stem, **sparse banded
  self-attention** (encoder window + per-bar summaries; decoder causal window + preceding BARs),
  per-bar summaries, difficulty conditioning, `BAR/POS/EOS` + 4 state heads, incremental KV cache.
- **Corpus** (`corpus.py`): live HF WebDataset reader (mania 4K, >= 50 notes, sane timing, zero
  key+slot collisions), `HF_ENDPOINT` support.
- **Training** (`train.py`, `scripts/train_stage1.py`): whole-song by default (`--crop` for
  windows), per-step JSONL logging, checkpoint/resume, validation cadence, length guard.
- **Inference** (`scripts/generate.py`): whole-song single pass with the KV cache, hold head/tail
  repair, `POS` masked by the current bar meter, `.osu` render, `.osz` packaging.
- **Evaluation** (`evaluate.py`): per-subdivision micro-F1 aggregation.
- **Correctness gates**: overfit-one-song, tokenizer round-trips, dense-vs-banded equivalence, the
  KV cache equals the uncached path, Stage 2 timing tests.

### Stage 1 - missing

- GPU support in the CLIs (section 3.1).
- Batching / gradient accumulation / length bucketing; augmentation; subdivision loss weighting;
  label smoothing; difficulty balance.
- Hyperparameters and model scale for the server run.
- Difficulty regressor, hold-length/density stats, comparison to GOCT / Mapperatorinator.

## 3. Path to server training

### 3.1 Hard blockers

- [ ] **GPU path.** `scripts/train_stage1.py` and `scripts/generate.py` never move the model to
      a device and `train.py` defaults to CPU, so they cannot use a GPU. Add `--device`, move the
      model and tensors, and consider AMP.
- [ ] **Server access and environment.** `~/.ssh/config` has `Kaichen` / `kc`, but the host key
      is not trusted (`Host key verification failed`) and no CUDA torch is confirmed. Install a
      CUDA build, confirm HF access, fetch the corpus, and regenerate the mel cache on the server
      (do not ship `.npy` files).
- [ ] **Throughput.** Batch 1 whole-song is wasteful on a GPU; add gradient accumulation at minimum.
- [ ] **Length guard.** `--max-enc-tokens` still skips long songs even though banded attention
      makes them feasible; `max_bars` is now 1024 (corpus max 473), so the guard can be relaxed.
- [ ] **Hyperparameters.** lr, schedule, epochs, hidden size (GOCT used 3+3, hidden 256, 8 heads;
      larger did not help there), band widths, stem strides.

### 3.2 Data and objective

- [ ] Decide corpus size and disk budget.
- [ ] Keep the filters: mania 4K, >= 50 notes, sane timing, zero key+slot collisions.
- [ ] Mirror augmentation (x4).
- [ ] Subdivision loss weighting and label smoothing 0.02.
- [ ] Balance the difficulty distribution; sparse low-difficulty charts are a known failure mode.

### 3.3 Evaluation and licensing

- [ ] Difficulty regressor for conditioning fidelity.
- [ ] Hold-length and density statistics.
- [ ] Compare against Stage 0 GOCT and Mapperatorinator.
- [ ] Data licensing (osu-terms) and storage estimate.

## 4. Verdict

A **pilot** run can start on the current code (batch 1, length guard, no augmentation) once a GPU is
reachable. A **formal** run should wait for section 3.1 (device path, server environment,
accumulation) and section 3.2 (augmentation and loss weighting), otherwise it will be slow and
under-regularised.

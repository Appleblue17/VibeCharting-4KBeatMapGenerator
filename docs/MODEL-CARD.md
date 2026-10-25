# Model card - 4K chart generator

## Recommended checkpoint

**`data/vc4k/out/v3.pt`** - the v3 backbone. 13,688,692 parameters, whole-song, difficulty-
conditioned, no plan head. It is the only checkpoint recommended for generation today.

| Property | Value |
| --- | --- |
| Architecture | `V2Model`: d_model 256, 6 encoder + 6 decoder layers, nhead 4 |
| Attention | banded self-attention (enc 64 / dec 16), banded cross-attention `cross_band=128`, RoPE |
| Tokenizer | R=48 positions/beat, 4 columns, joint 5^4 state head |
| Training | 10,000 steps from `ft_f5_step001500.pt`, lr 2e-4, accum 8, AMP |
| Data | full corpus (16,400), difficulty reweight 0.3/5.0, difficulty dropout 0.3 |
| Objective | struct CE + pos CE + joint-state CE + 0.5 bar-density |
| Config | `configs/v3.toml` |

## Plan head checkpoint (experimental)

`data/vc4k/out/v4a4_planlevel_events.pt` = v3 + a head-only-trained 8-bar plan head
(rows/bar, events/row, hold fraction). The head itself is calibrated (rows error ~8.9%, events
~9.6%), but the decoder conditioning path is not solved, so this checkpoint is a research artifact,
not a better generator. See [ISSUE-V4.md](ISSUE-V4.md).

## Generate

Sampling is required: greedy argmax collapses onto a coarse-grid template. The hold guard closes a
hold still open after `--max-hold-beats` beats (0 disables; default 32, against a human p99.99 of
about 40).

    PYTHONPATH=src .venv/bin/python scripts/generate.py \
        --osu data/vc4k/samples/<setid>_<bid>/<bid>.osu \
        --ckpt data/vc4k/out/v3.pt --out data/vc4k/out/chart.osu \
        --temperature 1.0 --seed 0 --max-hold-beats 32 --osz-dir data/vc4k/out

## Benchmark

30 held-out charts, difficulty-matched targets, T=1.0, seed 0. Stars are `rosu_pp`.

| metric | human | v3 |
| --- | --- | --- |
| rows/bar | 9.39 | 9.60 |
| cells/row | 1.445 | 1.594 |
| notes | 2052 | 2052 |
| jack | 0.023 | 0.111 |
| hold | 0.213 | 0.226 |
| density sd | 3.27 | 5.21 |
| one-hand max (beats) | 3.3 | 68.2 |
| rep25 / rep50 | .054 / .118 | .258 / .299 |
| ident_run max | 2.9 | 266 |
| star signed / abs | - | +0.74 / 0.95 |
| star slope | - | 1.64 |

The full table and the v4a comparison are in [EVALUATION.md](EVALUATION.md).

## Known limitations

- **Star error**: +0.74 signed, 0.95 absolute, slope 1.64 - the model over-reacts to difficulty.
- **Loops**: `ident_run` up to 266 rows (human 2.9); one-hand runs up to 68 beats (human 3.3).
- **Density allocation**: per-window rows/bar correlation with the human chart is 0.571 mean;
  section-level density is not controlled.
- **Holds**: without the guard, a hold can stay open to the end of the chart.
- **No human playability rating**; the 30-song metrics are automatic.


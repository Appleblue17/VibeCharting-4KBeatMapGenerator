# Evaluation

All numbers are on the fixed 30-song held-out set, difficulty-matched, T=1.0, seed 0, whole-song
generation with the hold guard. `v3` is `v3.pt`; `v4a` is the 3000-step plan-head fine-tune from
v3 (hidden injection; later found dead, see [ISSUE-V4.md](ISSUE-V4.md)).

## 30-song audit

| metric | human | v3 | v4a formal |
| --- | --- | --- | --- |
| rows/bar | 9.39 | 9.60 | 9.60 |
| cells/row | 1.445 | 1.594 | 1.535 |
| notes | 2052 | 2052 | 1926 |
| jack | 0.023 | 0.111 | 0.046 |
| hold | 0.213 | 0.226 | 0.199 |
| density sd | 3.27 | 5.21 | 4.14 |
| one-hand max | 3.3 | 68.2 | 23.2 |
| rep25 / rep50 | .054 / .118 | .258 / .299 | .117 / .184 |
| ident_run max | 2.9 | 266 | 84 |
| star signed / abs | - | +0.74 / 0.95 | +0.39 / 0.83 |
| star slope | - | 1.64 | 0.95 |
| star corr | - | 0.91 | 0.79 |

Caveat: the v4a gain is **not** attributable to the plan. The hidden projection stayed at its
zero-initialisation scale and the decoder output was bit-identical under predicted/mean/rolled
plans. The gain belongs to the extra 3000-step fine-tune (and the plan loss acting as an encoder
regulariser).

## Plan head (v4a.4 events, frozen v3 features)

| channel | chart-level error | window r |
| --- | --- | --- |
| rows/bar | 8.9% | 0.831 |
| events/row (tap + head + tail) | 9.6% | 0.737 |

The notes/row variant (tap + head) was worse (14.6%) and was dropped. The largest remaining song
error is 1677199 (events 21% low).

## Plan conditioning diagnostics

- **Hidden injection (v4a)**: dead. `plan_proj` mean |w| 1.5e-3; predicted = mean = rolled,
  bit-identical.
- **Additive logit bias (v4a.1)**: causally active (rolling changed outputs 5-26%) but uniformly
  sparser (notes 2150 vs 2636 human; stars -0.44/+0.92).
- **Margin measurement**: BAR/POS margin ~10 vs a plan shift of ~0.8; flips 0.1-0.5% of decisions;
  one-sided; required scale varies ~5x between songs.

## DAgger

The first run is **invalid** and no numbers from it are reported: the state loss was divided by the
sequence length instead of `COLUMNS`, and the teacher-forced half had no plan. Both are fixed
([ISS-V4-04](ISSUE-V4.md)); the run must be repeated before it is used as evidence.

## How to reproduce

The 30-song set is excluded from training by `--exclude-sets` in `configs/v3.toml`. Generation and
audit commands are in `docs/HPC.md`; the metrics live in `scripts/hpc/audit_compare.py`.


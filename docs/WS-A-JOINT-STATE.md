# WS-A result — the joint state head fixes the random-chord / jack over-production

Paired debug ablation on the debug queue, 2026-10-15. Two 500-step fine-tunes from
`formal4_15000`, **identical in every setting except the state head**
(`configs/dbg_joint15.toml` vs `configs/dbg_jointctrl.toml`). Both jobs import the same
checkpoint, so the step-1 losses are identical (train 3.1133, val 0.9677) and the comparison is
clean. The joint head is warm-started as the product of the checkpoint's per-column marginals, so
both arms begin at the *same function*; the joint CE is divided by `COLUMNS` to keep the state
term at the same scale. Jobs 13092816 (control) / 13092817 (joint), 18:36 / 18:10, exit 0.

## Training

| arm | params | val loss step 250 | step 500 |
|---|---|---|---|
| control (independent) | 18,235,415 | 0.9668 | 0.9824 |
| **joint (5⁴-way)** | 18,390,900 | **0.8714** | **0.8795** |

The joint arm's whole gain appears by step 250 and is stable, so the head learns the column
correlations quickly; 500 steps is enough for a signal.

## Generated style (3 songs; human reference in the last row)

`mask_ent` is the entropy of the 4-key chord shape (1.0 = uniform over the 15 shapes),
`jack` is the share of notes within ¼ beat of a same-column previous note.

| arm | T | notes/row | jack | mask_ent |
|---|---|---|---|---|
| control | 1.0 | 1.71 | 0.151 | 0.946 |
| **joint** | 1.0 | **1.23** | **0.036** | **0.736** |
| control | 0.5 | 1.47 | 0.093 | 0.835 |
| **joint** | 0.5 | **1.13** | **0.000** | **0.638** |
| human (30-chart ref) | – | 1.44 | 0.032 | 0.811 |

Per song (T=1.0, notes/row / jack / mask_ent):

| song | control | joint |
|---|---|---|
| 1412241 | 1.67 / 0.179 / 0.940 | 1.32 / 0.014 / 0.788 |
| 1941403 | 1.80 / 0.263 / 0.963 | 1.17 / 0.076 / 0.707 |
| 200552 | 1.66 / 0.011 / 0.935 | 1.19 / 0.017 / 0.713 |

Every song moves the same way. At T=1.0 the joint head lands on the human jack rate (0.036 vs
0.032) and *below* the human shape entropy (0.736 vs 0.811); at T=0.5 it overshoots
(mask_ent 0.638, notes/row 1.13, zero jacks). So the correction is real and, if anything, stronger
than needed — a tunable operating point, not a marginal effect.

## Mechanism confirmed: it is the joint *sampling*, not the marginals

Teacher-forced calibration on the same 4 held-out charts:

| arm | argmax active keys/row (true 1.768) | jack/row argmax (true 0.128) | expected/true |
|---|---|---|---|
| control | 1.743 | 0.240 | 0.986 |
| joint | 1.731 | 0.234 | 0.981 |

The per-column *marginals* are essentially unchanged by the joint head. The entire generated-chart
improvement therefore comes from drawing the chord from the joint instead of the product of four
marginals — exactly the STYLE-AUDIT §2 diagnosis and the DEVELOPMENT-LOG note that "sampling the
joint pattern should be better".

## WS-A does not touch cross-attention (WS-B is still needed)

Measured on both arm checkpoints, same song (`587439_1243935`, teacher-forced):

| arm | summary_mass | norm. entropy | near_mass | corr(att, true) |
|---|---|---|---|---|
| control | **0.002** | 0.618 | 0.038 | +0.98 |
| joint | **0.002** | 0.616 | 0.038 | +0.98 |

The joint head is the final linear layer on the decoder hidden state; it does not change the align
loss or its zero-mass-on-summaries target, so the decoder's access to the global context is
unchanged. WS-A fixes the *chord/state* defects; WS-B (summary mass, attention spread) remains a
separate, still-open problem. (The short-song numbers differ in scale from the long-song probe in
STYLE-AUDIT §1 — entropy 0.62 vs 0.23 — but the arm-vs-arm comparison is the point.)

## Caveats

- 3 songs, 1 seed, 500 steps, one warm start. The val gain is large and consistent but this is not
  yet a full-run result.
- The joint head over-corrects at T=0.5: charts are sparser and more repetitive than the human
  reference. The useful range is probably T=1.0 or a joint head with a lighter schedule.
- 1941403 at T=1.0 now over-generates rows (16.4 rows/bar vs 13.2 control) while under-producing
  chords — the intended trade (spend density on rows, not simultaneous notes), but it needs
  watching against the star rating.

## Next

1. **Promote the joint head** to the next objective revision (it is a strict improvement on the
   named defects); decide the temperature/weight from a short tune.
2. Finish the state-head work: a longer run (2k+ steps) to check the val curve and the row
   over-generation, and re-check the star rating / difficulty control.
3. Then WS-B (attention: stop zeroing the summaries) and WS-C2/C3 (16th-vs-24th probe,
   split-temperature decode).

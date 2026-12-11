# v5 evaluation summary

All numbers below use the production checkpoint `v5_stage2.pt` unless stated otherwise. The raw
experiment log is [EXPERIMENTS.md](EXPERIMENTS.md); this page is the consolidated view for the
model card and the report.

## Protocol

- **eval15**: 15 held-out beatmap sets (the first split), seed 0, difficulty set to the human
  chart's osu star, unconditional style, predicted plan. Stars are `rosu_pp`; texture metrics are
  computed from the rendered chart; MSD is Etterna 0.72.3.
- **eval15b**: the other 15 held-out sets, same conditions. It is harder than eval15.
- **style sweep**: 6 held-out songs x 2 seeds, `cfg_scale=2.0`, one style dimension swept
  `-2 -> +2` with the other six fixed to that song's human baseline; rescored with Etterna.
- Human reference columns are the human charts on the same songs.

Metric definitions:

- `hold` = hold objects / notes;
- `ident_run` = longest run of consecutive rows with the same column set;
- `one_hand` = longest run (beats) of rows playable by one hand (columns 0-1 or 2-3);
- `rep25` / `rep50` = share of close consecutive row pairs (gap <= 0.25 / 0.5 beat) sharing a
  column - a jack-texture measure, not a loop count;
- n-gram warnings use the rhythm-aware top-16 repeated-row counter.

## 1. Held-out quality

| metric | human eval15 | v5 stage2 eval15 | human eval15b | v5 stage2 eval15b |
| --- | ---: | ---: | ---: | ---: |
| star signed | - | -0.07 | - | - |
| star abs | - | **0.43** | - | **0.55** |
| star slope | - | 0.95 | - | - |
| star corr | - | 0.91 | - | - |
| \|err\|>2 | - | 0/15 | - | - |
| MSD Overall abs | - | **1.32** | - | **1.85** |
| hold | 0.242 | 0.218 | 0.190 | 0.181 |
| ident_run mean / max | 4.13 / 15 | **4.13 / 9** | 3.27 / 7 | 3.73 / 12 |
| one-hand mean / max | 2.70 / - | **2.67 / 6.5** | 2.86 / 7.2 | 2.53 / 5.0 |
| rep25 | 0.095 | **0.064** | 0.034 | 0.096 |
| n-gram warnings | 1/15 | **0/15** | - | - |

The model is well calibrated on average (signed ~0) but compresses the difficulty range
(slope 0.95) and its errors grow on harder songs. eval15b is the stress test: all metrics get
worse, but hold, ident and one-hand stay in a usable band rather than collapsing.

### MSD (eval15, seed0)

Evaluated by rescoring the 15 generated charts, not by the model's condition.

| dimension | raw delta | z delta |
| --- | ---: | ---: |
| Overall | +0.64 | +0.09 |
| Stream | +0.47 | -0.03 |
| Jumpstream | -0.12 | -0.48 |
| Handstream | -1.23 | -0.81 |
| Stamina | +0.64 | +0.03 |
| JackSpeed | +0.45 | +0.03 |
| Chordjack | -0.11 | -0.38 |
| Technical | +1.08 | +0.46 |

Overall raw correlation is 0.96 and slope 1.10; absolute error is 1.32 and grows with difficulty.
Because style was not supplied at generation, the seven deltas describe the unconditional prior
relative to the human charts, not style-target calibration.

## 2. Style controllability

cfg=2.0, 6 songs x 2 seeds:

| dimension | positive seeds | positive songs | median delta | mean delta | Overall raw delta | verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Jumpstream | 10/12 | 6/6 | +1.37 | +1.23 | **-1.34** | usable |
| JackSpeed | **12/12** | 6/6 | +0.87 | +1.29 | +0.69 | usable |
| Stamina | 9/12 | 6/6 | +0.39 | +1.27 | **+3.47** | not usable (Overall confound) |

- cfg=1.0 is too weak: medians are +0.11 to +0.35.
- Requested `-2 / +2` produces about `-0.5 / +0.7` for Jumpstream and `-0.35 / +0.95` for
  JackSpeed: the direction is learned, the absolute amplitude is only **30-33%** of the request.
- Stream, Handstream, Chordjack and Technical do not show a reproducible direction.
- Stamina's apparent effect is driven by one song/seed and raises MSD Overall; do not expose it as
  a reliable control.

## 3. Repetition repair

Min-gap repair is on by default in the product pipeline. Threshold:
`clamp(105 - 9*star, 30, 100)` ms.

| case | before | after |
| --- | --- | --- |
| `2170099_4579793` notes | 656 | 619 |
| `2170099_4579793` star | 5.52 | 4.74 |
| `2170099_4579793` rep25 | 0.436 | **0.116** |
| `1602476_3272578` | - | unchanged |

This fixes pathological same-column jacks (the main visible failure), but it does not remove
long identical-chord loops or all repetition on hard songs. It is a repair, not a training fix.

## 4. Stage 3 negative result

The DAgger + contrastive-repetition stage started from stage 2 and ran 4,000 steps. It was
rejected:

| checkpoint | star abs | hold | ident mean / max | one-hand max | rep25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| stage2 | **0.43** | **0.218** | **4.13 / 9** | **6.5** | **0.064** |
| stage3 seed0 | 0.64 | 0.054 | 8.93 / 25 | 16.5 | 0.142 |
| stage3 seed1 | 0.52 | 0.056 | 5.33 / 13 | 32.8 | 0.070 |
| stage3 seed2 | 0.38 | 0.041 | 6.73 / 31 | 10.5 | 0.125 |

Diagnosis: the stage-2 policy's own prefixes already contained long jacks (prefix `ident_run`
max 52 vs human 21), and DAgger amplified them; the hold head's teacher-forced marginal did not
change, so the generated hold collapse is a secondary effect of the degenerate mode. The
production checkpoint remains stage 2.

## 5. Baselines and negative results

- **v3** (13.7M, no style/plan): 30-song star +0.74/0.95, slope 1.64, `ident_run` max 266,
  one-hand max 68.2. v5 is a large improvement on loops and hold, not only on stars.
- **v4a plan line**: hidden plan projection was dead; logit bias was one-sided; the coupled plan
  never passed the gate. Best plan-free checkpoint `v4a21` seeded v5.
- **v7** (8k charts, 8D style): 3-song probe looked competitive (star abs 0.23, MSD abs 1.11), but
  full eval15 collapsed (star abs 0.71, MSD abs 2.76, ident 7.93/23). Archived; do not use.
- **v5 stage3**: above. Archived.

## 6. What these numbers do not establish

- Human playability or enjoyment; no large-scale playtest was run.
- State-of-the-art against Mapperatorinator or GOCT on a shared benchmark.
- Robustness to arbitrary audio, variable BPM, or non-4K key counts.
- That the style interface is product-ready beyond a Jumpstream/JackSpeed demo.

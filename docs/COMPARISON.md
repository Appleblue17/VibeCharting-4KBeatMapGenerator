# Mapperatorinator comparison (30 held-out charts)

The original goal was to match or beat Mapperatorinator. This is the first head-to-head. It uses the
same metric code as our acceptance benchmark (scripts/score_chart.py, identical to
audio_alignment_report.py) on the 30-chart held-out split.

## Protocol

- Songs: the 30 held-out charts from val_folders(charts=30, limit=10000, seed=0, top_n=10000,
  rank_by=playcount) - held out from **our** training.
- Our models: dbg_ctrl.pt (15k + 4000-chart fine-tune, our best observed) and formal4_15000.pt
  (plain 15k), whole-song decode, T=1.0, seed 0, hold guard 32.
- Mapperatorinator: V32, gamemode=3 (mania), keycount=4, difficulty = the human star rating,
  in_context=[TIMING] with the human .osu as timing reference, temperature 0.9 / top_p 0.9 (its
  defaults), seed 0. Ran offline on a cached checkpoint.
- Metric: per-bar corr(rows/bar, bar energy), row count, quiet fraction, max hold (beats).

## Summary (n = 30)

| model | mean corr | mean rows | mean quiet | mean max hold |
|---|---|---|---|---|
| human reference | +0.540 | - | 5.5% | - |
| **our_best (dbg_ctrl)** | **+0.550** | 1485 | 6.2% | 8.9 |
| our_15k (formal4_15000) | +0.485 | 1357 | 6.2% | 13.5 |
| **Mapperatorinator V32** | **+0.487** | **1272** | 6.0% | 28.5 |

Paired, same songs:

| comparison | mean corr delta | t | wins |
|---|---|---|---|
| our_best - Mapperatorinator | **+0.063** | **2.32** | 22/30 |
| our_15k - Mapperatorinator | -0.002 | -0.06 | 12/30 |
| our_best - our_15k | +0.065 | 2.47 | 21/30 |

Corr winners across the 30: our_best 18, our_15k 6, Mapperatorinator 6.

## What the numbers say

- **Our best model beats Mapperatorinator on energy alignment**: +0.063 mean corr, t=2.32, winning
  22 of 30 songs. Plain 15k is a dead tie with it (-0.002).
- **Mapperatorinator produces fewer rows** (1272 vs our 1485/1357), i.e. it over-produces less, which
  is closer to human density. This is the same over-production weakness our ablations kept finding.
- Quiet fraction is essentially identical across all three (~6%).
- **Both systems have the abandoned-hold bug.** Mapperatorinator's max hold averages 28.5 beats
  because of one catastrophic chart: 598277_1266266 with a **736-beat** hold (its own version of the
  bug our hold guard fixes). Excluding it, its holds are short. Our guard bounds ours at 32.
- On individual songs the ordering flips a lot (e.g. 2021201: mapper +0.73 vs our_best +0.51;
  1961221: our_best +0.85 vs mapper +0.56), so the mean is driven by our wins being larger than our
  losses, not by uniform dominance.

## Caveats

- **Dataset overlap.** Both systems trained on project-riz/osu-beatmaps. Our 30 songs are held out
  from our training, but may be in Mapperatorinator's. Any advantage is therefore a lower bound on
  Mapperatorinator's quality, and this cannot be fully corrected without out-of-distribution songs.
- **Metric proxy.** corr(rows, energy) measures music-following, not playability or chart quality.
  Mapperatorinator is built for rankable-quality maps and may win on human playtest, which has not
  been run.
- **Single seed, n=30.** Our best model's edge over 15k is itself seed-variable; Mapperatorinator's
  spread across seeds is not measured here.
- Mapperatorinator's output is post-processed by its own timing/snap pipeline; we score the .osu it
  emits.

## Reproduce

    # job scripts/hpc/mapperator_full.sbatch (cluster)
    sbatch scripts/hpc/mapperator_full.sbatch

The raw log is /hpc2hdd/home/dsaa2012_056/vc4k_test/logs/mapper_full_13075859.out; the summary
script is scripts/hpc/summarize_mapper.py.

## Subjective follow-up

A 5-song blind, difficulty-matched playtest was run after this benchmark. The listener preferred
Mapperatorinator or the human chart over ours on every song where detail was given, despite our corr
win: our charts were called jack-heavy/rhythmically plain with missed 16ths and over-long holds, while
Mapperatorinator's were cleaner but had too many short holds and occasional overlapping holds. The
corr metric does not capture this. See [PLAYTEST.md](PLAYTEST.md).

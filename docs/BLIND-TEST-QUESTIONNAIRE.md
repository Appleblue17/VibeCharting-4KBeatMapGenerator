# Blind-test questionnaire (template)

Status: template for the single-rater pilot. Do not fill this in until the blinded A/B/C packages
are ready.

## Purpose

Compare three charts for the same song without knowing which system produced each one. The
questionnaire is intentionally closed-form: rate and tick boxes, not free-form descriptions.

Difficulty match is **not** rated by the listener. It is computed offline from osu star and Etterna
MSD, because star is visible in osu! and a human rating would be circular.

## Blinding

- Each song is packaged as one .osz with three difficulties, labelled A, B, C in random order.
- Creator names, beatmap IDs, tags, and version strings are stripped.
- Do not inspect the .osu files or the package metadata.
- Record only the song code (S01-S15). The A/B/C mapping stays with the experimenter.

## Session

- 15 songs, split into three sessions of five songs if needed.
- For each song: listen once, then play A, B, C in the given order.
- Do not replay a chart more than twice; if a chart is unplayable, stop and rate it.
- Rest between sessions; fatigue affects the ratings.

## Participant

- Participant ID: __________
- 4K experience: [ ] <1 year  [ ] 1-3 years  [ ] 3-5 years  [ ] 5+ years
- Comfortable star range: [ ] 2-3  [ ] 3-4  [ ] 4-5  [ ] 5-6  [ ] 6+
- Device: [ ] keyboard  [ ] other: __________
- Familiar with any of the songs? [ ] no  [ ] yes, which: __________

## Rating scales

**Playability (1-5)**

| score | meaning |
| ---: | --- |
| 1 | unplayable, impossible patterns |
| 2 | major problems, many misses |
| 3 | playable but with noticeable issues |
| 4 | good, only minor issues |
| 5 | excellent, no issues |

**Pattern quality (1-5)**

| score | meaning |
| ---: | --- |
| 1 | mechanical or random; no musical pattern |
| 2 | weak patterning |
| 3 | acceptable |
| 4 | good, coherent patterns |
| 5 | strong, varied, musical |

**Repetition**: N = no abnormal repetition; S = some noticeable repetition; X = severe loop or
mechanical repetition.

**Jack / hand strain**: N = none; S = some long same-column or one-hand strain; X = severe,
clearly unplayable.

**Hold handling**: G = natural / no issue; F = too few holds; M = too many holds; B = broken or
invalid holds.

**Sync**: G = aligned; M = minor misalignment; B = obvious misalignment.

**Would play again**: Y / N.

## Per-song form

### S01

Overall rank (1 = best, 3 = worst; no ties): A ___  B ___  C ___

| Chart | Playability 1-5 | Pattern 1-5 | Repetition N/S/X | Jack/hand N/S/X | Hold G/F/M/B | Sync G/M/B | Again Y/N |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| A |  |  |  |  |  |  |  |
| B |  |  |  |  |  |  |  |
| C |  |  |  |  |  |  |  |

Optional comment (one line): ______________________________________________

### S02

Overall rank: A ___  B ___  C ___

| Chart | Playability 1-5 | Pattern 1-5 | Repetition N/S/X | Jack/hand N/S/X | Hold G/F/M/B | Sync G/M/B | Again Y/N |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| A |  |  |  |  |  |  |  |
| B |  |  |  |  |  |  |  |
| C |  |  |  |  |  |  |  |

Optional comment: __________________________________________________________

Continue the same block through S15.

## Post-session questions

1. Which song was easiest to judge? __________
2. Which song was hardest to judge? __________
3. Did any chart have an obvious failure not covered above? [ ] no  [ ] yes: __________
4. Did you notice a chart that seemed clearly human / clearly machine-generated?
   [ ] no  [ ] yes, song and label: __________

## Files

- Machine-readable rankings: blind/questionnaire_rankings.csv
- Machine-readable ratings: blind/questionnaire_ratings.csv
- One row per song in rankings; one row per chart in ratings.

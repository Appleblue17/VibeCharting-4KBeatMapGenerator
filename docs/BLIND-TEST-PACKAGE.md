# Blind-test package

Status: generated for the single-rater pilot (15 held-out songs).

## What is in the package

Each song is one \`.osz\` with three difficulties:

- \`A.odifficulty\`, \`B.odifficulty\`, \`C.odifficulty\`;
- the labels are randomly permuted per song;
- the audio, title, and artist are identical across the three charts;
- creator names, beatmap IDs, tags, and version strings are stripped.

The three sources are the human chart, Mapperatorinator v32, and v5 stage2 with the early-BAR gate
and min-gap repair. The A/B/C mapping is stored separately and is not included in the package.

## How to run the pilot

1. Install the 15 \`.osz\` files in osu! and open them in osu!mania.
2. Do not inspect the \`.osu\` files or the package metadata.
3. Split the songs into three sessions of five to reduce fatigue.
4. For each song, play A, B, and C in the given order and fill one row per chart in
   [BLIND-TEST-QUESTIONNAIRE.md](BLIND-TEST-QUESTIONNAIRE.md).
5. Difficulty match is not rated by the listener; it is computed from osu! star and MSD and is
   reported separately.
6. Return the two CSV files (rankings and ratings) plus any optional comments.

## Notes

- The pilot is single-rater and is reported as a pilot, not as a population study.
- If a chart fails to load or has an obvious technical defect, mark it in the comment column rather
  than skipping the song.
- Do not compare the charts to the human chart; the task is to judge each chart on its own and then
  rank the three.

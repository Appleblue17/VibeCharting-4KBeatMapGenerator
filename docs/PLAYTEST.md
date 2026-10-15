# Subjective playtest - 5 blind charts (v2)

Protocol: each song shipped three difficulty-matched charts, S<n>-A/B/C v2, with neutralised
metadata. Star ratings were matched (see data/vc4k/playtest/KEY.md). The listener did not see the
key while playing. This is the first playability evidence, and it does **not** follow our
energy-correlation metric.

## Decoded results

| song | A | B | C | listener's preference |
|---|---|---|---|---|
| S1 Triple Baka | **ours** | Mapperatorinator | human | B > C > A (mapper/human over ours) |
| S2 Noi! | Mapperatorinator | **ours** | human | "all good"; ranking B<A<C (ordering to confirm) |
| S3 I will | Mapperatorinator | human | **ours** | A ~ B > C |
| S4 Where Our Blue Is | Mapperatorinator | **ours** | human | not commented |
| S5 Songs Compilation | human | **ours** | Mapperatorinator | A > C > B (human/mapper over ours) |

## Raw comments (decoded)

**S1** - A (ours): jack style, messy/irregular placement, some 16ths not captured, almost no holds.
B (Mapperatorinator): good, clean placement, captures details, uses holds for the bass.
C (human): many holds, not bad at following the music, but many short holds whose release does not
land on the beat.

**S2** - all good; when pressed, ranked B<A<C.

**S3** - A (Mapperatorinator): very good, captures beat detail, holds follow the emotion, beautiful
placement. B (human): similar to A, progressive difficulty, captures a non-regular opening rhythm.
C (ours): different style, rhythm relatively plain (mostly 8th), more jack style.

**S5** (long, 8:20; sampled slices) - A (human): excellent LN map, good placement and expressiveness.
B (ours): jack, plain rhythm; several very long holds near the end plus consecutive same-column notes;
occasional 16th double-jacks that hurt playability. C (Mapperatorinator): overall good, but many short
holds, density does not match the music emotion (boring in the chorus near the end), and at 2996x
there are overlapping holds where autoplay misses.

## Takeaways

1. **Our corr advantage does not translate to playability.** Ours won corr on 18/30 including some of
   these songs, yet was the least preferred where detail was given (S1, S3, S5).
2. **Our recurring defects, named by a listener:** jack-heavy / rhythmically plain (mostly 8ths),
   messy irregular placement, missed 16ths, and over-long holds near the end of a song. These match
   the pattern stats (high jack_frac, over-dense rows) and the abandoned/long-hold issue.
3. **Mapperatorinator's defects are different:** too many short holds, density that stops tracking
   the music, and occasionally overlapping holds (an illegal object; autoplay misses it). It was
   preferred on S1/S3 and competed on S5 because its placement is clean and its difficulty control
   is accurate.
4. **The human reference is not perfect either:** the S1 human chart has short holds that release off
   the beat. Subjective scoring should not treat the human chart as ground truth.
5. **Long holds are still a problem at our guard limit.** The S5 complaint about "very long holds
   near the end" is at the 32-beat guard cap. Lowering the default (e.g. 16 beats) is worth testing.

## Follow-ups this suggests

- Style, not alignment: reduce jack runs and add rhythm variation; teach holds to start on sustained
  energy and end on the beat, and to match hold density to the music.
- Finer onset capture (the encoder is 8x coarser than the output grid, ISS-26) for the missed 16ths.
- Lower the hold-guard cap and re-check by ear.
- Verify Mapperatorinator's overlapping holds and decide whether to penalize them in the comparison.

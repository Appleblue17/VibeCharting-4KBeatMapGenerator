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

## Second round, ft1500 vs Mapperatorinator vs human (4 songs, blind)

Protocol: each song shipped as one `.osz` with three neutral difficulties A/B/C - ours (ft1500, T=1.0),
Mapperatorinator V32 at the human star rating, and the human reference chart - sharing one audio,
with `Creator` and online IDs blanked and A/B/C shuffled independently per song. Listener ranked
blind; the key was not shown while playing. Star ratings in parentheses are from the imported charts.

| song | target | A | B | C | ranking |
|---|---|---|---|---|---|
| Shoujo A | 5.62 | human (5.61) | **ours (5.95)** | mapper (3.56) | B > A > C |
| Somewhere I Belong | 4.06 | mapper (2.66) | **ours (3.61)** | human (4.05) | B > A > C |
| NULCTRL EX | 2.68 | human (2.68) | ours (3.03) | mapper (2.66) | A > C > B |
| 2DF2 | 2.14 | ours | human | mapper | B > C > A |

Decoded:

| song | 1st | 2nd | 3rd |
|---|---|---|---|
| Shoujo A | ours | human | mapper |
| Somewhere I Belong | ours | mapper | human |
| NULCTRL EX | human | mapper | ours |
| 2DF2 | human | mapper | ours |

Aggregate mean rank (1 = best): **human 1.75, ours 2.00, Mapperatorinator 2.25.** Head-to-head:
ours vs Mapperatorinator **2-2**, ours vs human **2-2**, human vs Mapperatorinator **3-1**.

Comments (decoded): Shoujo A - ours "excellent, catches the beats and rhythm accurately, uses
different patterns to match the mood"; human "very good jack map, beautiful and regular" but monotone;
Mapperatorinator "clearly too low difficulty ... some empty parts in the climax". Somewhere I Belong -
ours "catches the music better, especially the stresses"; Mapperatorinator "regular, okay but not
excellent"; human is an LN map whose hold endings do not land on beats. NULCTRL EX - human "good,
repeated patterns that just fit this song"; Mapperatorinator "good, catches the details"; ours
"slightly off the music sometimes". 2DF2 - all good; ours "a little not consistent across the song".

Difficulty accuracy where ratings were reported:

| target | ours | Mapperatorinator | human |
|---|---|---|---|
| 5.62 | 5.95 (+0.33) | **3.56 (-2.06)** | 5.61 (-0.01) |
| 4.06 | 3.61 (-0.45) | **2.66 (-1.40)** | 4.05 (-0.01) |
| 2.68 | 3.03 (+0.35) | 2.66 (-0.02) | 2.68 (0.00) |

Takeaways:

1. **The energy-correlation metric does not predict preference.** It disagreed with the listener on
   2 of 4 songs, both by a wide margin: on Shoujo A it favoured Mapperatorinator (+0.45 vs our +0.05)
   but the listener ranked Mapperatorinator last; on NULCTRL EX it favoured ours (+0.68 vs +0.34) but
   the listener ranked ours last. Corr is a music-following proxy, not a quality metric.
2. **We are now competitive with Mapperatorinator** (2-2 head-to-head, better mean rank), unlike the
   first round where the listener preferred Mapperatorinator wherever detail was given. Our wins are
   the two harder songs; the losses are the two easiest, where the human's economical repeated
   patterns beat our less consistent placement.
3. **We are also 2-2 against the human reference**, and beat it on two songs, so the human chart is no
   longer uniformly ahead.
4. **Mapperatorinator's difficulty control failed on the hard songs** (3.56* for a 5.62* target,
   2.66* for 4.06*), which drove the Shoujo A loss. Ours stayed within 0.45* on these (Heavenly Blast
   is the known exception at 7.19* for a d=4 request).
5. Remaining defect: low-difficulty consistency ("slightly off the music", "not consistent across the
   song").

Caveat: n=4, one listener, one seed. The next round should add more easy songs and a second seed.

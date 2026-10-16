# v2 style regression: hand-pair alternation and its density collapse

Playtest of formal5 (v2, 15k steps) reported two style problems that v1 (formal4) did not show:

1. the model leans on the "12 chord - 34 chord - 12 chord ..." figure (consecutive two-note chords
   alternating between the left pair columns {0,1} and the right pair {2,3}) in every song;
2. in steady sections it suddenly thins out into an easier pattern.

Method: scripts/style_probe.py. A "pair chord" is a row whose active columns are exactly {0,1} or
exactly {2,3}; an "alternating run" is a maximal run of consecutive rows that alternate between the
two pairs. The human baseline is every local chart with >=50 rows (205 charts).

## Finding 1 - the pair alternation is used ~2x too much

| | pair-chord share | runs>=8 per chart | longest run |
|---|---|---|---|
| human corpus (205 charts) | mean 0.138, p90 0.218, p99 0.338 | mean 0.68, p90 2.0, p99 7.9 | mean 5.9, p90 10.6, p99 25.8 |
| formal4 v1, T=1.0 | 0.137 | 1.0 | 9.5 |
| **formal5 v2, T=1.0** | **0.270** | **4.5** | **17.5** |
| **formal5 v2, T=0.7** | **0.304** | **5.5** | **25.2** |

formal5's *average* chart sits near the human 99th percentile for long alternating runs. The worst
case is 1412241_2911240 (4.94*): pair share 0.427, 13 runs of length >=8, longest run **43** rows.
v1 sits on the human baseline, so this is a v2 regression, not the corpus.

## Finding 2 - the "density collapse" is that same pattern

1412241_2911240, formal5 T=1.0, per 8-bar block (style_probe --song ... --chart ...):

| bars | 24 | 48 | 64 | **72** | **80** | **88** | **96** | **104** | **112** | 120 | 128 | 136 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rows | 116 | 65 | 121 | **42** | **52** | 84 | 71 | 82 | 67 | 73 | 70 | 61 |
| pair% | .13 | .14 | .04 | **.02** | **.19** | **.67** | **.65** | **.74** | **.90** | .55 | .49 | .79 |
| energy | 104 | 98 | 96 | **101** | **105** | 104 | 109 | 110 | 110 | 108 | 104 | 92 |

The reference chart keeps ~100-130 rows/block across this whole span at pair 0.10-0.44; formal4 keeps
~110-141 rows at pair 0.08-0.27. formal5 drops to 42-84 rows while the energy is flat or rising, and
from bar 88 on it spends 55-90% of its rows on the pair alternation. So the "easier pattern" it
switches into *is* the left/right pair figure, and the density drop is partly a consequence: a pair
chord carries two notes, and committing to the alternation excludes the denser vocabulary.

## What it is not, and what to test

The regresser is v2 as a whole. v2 changed three things at once (banded cross-attention, no per-bar
summary tokens, joint 5^4 state head); v1 formal4 has the human pair share and v2 does not, so the
change is in that set. The cheap way to localise it is to generate the same charts from the 500-step
debug checkpoints that vary one factor and run style_probe on them:

- dbg_v2ctrl    dense cross-attention, no summaries, no align, joint head (isolates the band);
- dbg_attn_nosum  v1 stack, no summaries, align kept, independent head;
- dbg_joint15   summaries + align, joint head.

If dbg_v2ctrl matches formal5, the band is not the cause and the objective (no summaries / joint
head) is. Candidate fixes, in rough order of cost: a sampling-time penalty on repeated pair
alternation; restoring a lightweight global context token; or a training regulariser on the state
head's pair-alternation mode.

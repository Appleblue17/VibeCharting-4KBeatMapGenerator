# WS-B result — the summary channel reopens, but is it *used*?

Four paired 500-step fine-tunes from the accepted WS-A model (`dbg_joint15`, joint state head),
identical except the attention-align target. `align_summary_mass` is the share of target mass on
the per-bar summaries; `align_sigma` and `align_weight` are the strength knobs. Jobs
13093919 (ctrl) / 13093921 (b1) / 13093922 (b12) / 13093923 (b12w), all exit 0.

| arm | summary mass | σ | weight | **summary_mass** | norm. entropy | near_mass | corr |
|---|---|---|---|---|---|---|---|
| ctrl | 0 | 1.5 | 1.0 | **0.000** | 0.237 | 0.624 | +1.00 |
| b1 | 0.1 | 1.5 | 1.0 | **0.081** | 0.306 | 0.564 | +1.00 |
| b12 | 0.1 | 8 | 1.0 | **0.084** | 0.473 | 0.172 | +1.00 |
| b12w | 0.1 | 8 | **0.3** | **0.083** | 0.468 | 0.203 | +1.00 |

**The fix works at the attention level.** A dead channel (0.000) is now read: ~0.08 of the mass sits
on the summaries (the target was 0.10), alignment is unchanged at corr +1.00, and widening σ turns
the razor spike into a broad distribution (entropy 0.24 → 0.47, near_mass 0.62 → 0.17). Reducing
the weight to 0.3 (b12w) keeps all of it and gives a better val fit than σ=8 at weight 1.0
(0.8927 vs 0.9024), so **yes, the strength can be reduced once the target is fixed.**

## But using the summaries is a different matter

`probe_context.py` replaces the summary rows of the memory with their cross-bar mean and measures
the change in the joint head's top-1 token:

| arm | top-1 agree | mean KL | gate |
|---|---|---|---|
| ctrl | 1.0000 | 0.000000 | – |
| b1 | 0.9995 | 0.000008 | |
| b12 | 0.9990 | 0.000010 | |
| b12w | 1.0000 | 0.000016 | **> 1e-3 not met** |

The mass is ~15× the control but the *decisions* are still essentially indifferent to which summary
is where. The summaries are being attended to without being routed into the output — plausibly a
"sink" that satisfies the alignment target, and/or mean-pooled summaries are redundant with the
local audio the decoder already reads. So the acceptance gate is **half met**: `summary_mass` yes,
causal use no.

## Style did not regress

T=1.0 mean over the 3 songs (WS-A joint reference in the last row):

| arm | notes/row | jack | mask_ent |
|---|---|---|---|
| ctrl | 1.26 | 0.023 | 0.753 |
| b1 | 1.25 | 0.019 | 0.741 |
| b12 | 1.26 | 0.026 | 0.756 |
| b12w | 1.25 | 0.029 | 0.744 |
| WS-A joint | 1.23 | 0.036 | 0.736 |

All within the ctrl's own run-to-run spread, so the target change is style-neutral — but it also
does not improve placement, consistent with the KL being ~0.

## The sink is confirmed — and the target design causes it

`probe_context.py` now also **rolls** the summaries one bar and applies a fixed random
**permutation** (both keep the summary content but move it to the wrong bar), short song
`587439_1243935`:

| checkpoint | cross-bar mean KL | roll 1 bar KL | permutation KL | zero KL |
|---|---|---|---|---|
| dbg_joint15 (WS-A base) | 0.000000 | **0.000000** | **0.000000** | 0.113780 |
| dbg_attnctrl | 0.000000 | **0.000000** | **0.000000** | 0.092763 |
| dbg_attnb1 | 0.000372 | **0.000000** | **0.000000** | 0.077718 |
| dbg_attnb12 | 0.000314 | **0.000000** | **0.000000** | 0.022222 |
| dbg_attnb12w | 0.000172 | **0.000000** | **0.000000** | 0.025027 |

Rolling and permuting are **exactly zero**: the decoder cannot tell which bar's summary sits where.
Only zeroing the summaries moves the output, and only because they are also inputs to the *encoder*
(every audio token attends to every summary), not because the decoder reads them. The WS-B arms gain
a small sensitivity to the summary *average* (0 → ~3e-4) but none to per-bar content.

**Why — and this is a design error in B1 as written.** The target is
`0.9·Gaussian(audio) + 0.1·uniform(all summaries)`. Uniform mass over *all* summaries teaches the
decoder to spread its summary attention over every bar, so the cross-attention value is a global
average — invariant to roll and permutation by construction. The "summary-mass fix" opens the
channel but manufactures a sink; it cannot create per-bar memory.

## B2 results — bar-conditioned target, and no summaries

Jobs 13095526 (`b2a`, own-bar target) / 13095527 (`nosum`, `use_summaries=false`), both
completed.

**b2a (0.6 on the row's own bar, 0.2 each neighbour).** `summary_mass = 0.087` and the
cross-bar-mean KL rises to **0.001299** (above the 1e-3 gate) — so aiming the mass at the own bar
*does* make the decoder read the summary aggregate. But **roll and permutation are still exactly
0.000000**. The decoder uses the summaries permutation-invariantly: a global average, never per-bar
content. Aiming the target at the own bar did not create per-bar memory in 500 steps.

**nosum (audio-only encoder, alignment loss kept).** Attention still tracks the music
(corr +1.00, |att−true| 0.64 beats, 0.967 of the mass within ±8 tokens). Style at T=1.0, mean over
the 3 songs, is if anything *better* on the named defects:

| arm | notes/row | jack | mask_ent |
|---|---|---|---|
| ctrl | 1.26 | 0.023 | 0.753 |
| nosum | 1.12 | 0.005 | 0.648 |
| WS-A joint | 1.23 | 0.036 | 0.736 |

but it is sparser and occasionally erratic (200552 T=1.0: 4.6 rows/bar, no 16ths; 1941403 T=0.5:
0.61 triplet share). Val 0.8916 vs ctrl 0.8865. Whether it *follows the music* as well needs the
per-bar energy correlation / listening check, not the token metrics.

**Reading.** The summary mechanism is not per-bar memory in any configuration we have tried; it is a
permutation-invariant global bias, and it can be dropped without an obvious style cost. Together with
the ±8-token attention radius, the clean next architecture is **banded cross-attention** with the
global channel either removed or replaced by a small fixed set of global tokens — not more attempts
to make per-bar summaries work.

## Next — put the mass on the row's *own* bar

The row's bar index is already computed in `train.alignment_index`. Return it and target the mass at
`audio_len + bar` (optionally a ±1-bar window) instead of uniformly. Then re-run this probe: if roll
and permutation become non-zero while the mean stays small, the decoder is reading per-bar content
and WS-B is genuinely fixed. If the per-bar target still leaves permute at zero, the mean-pooled
summary is too homogeneous and the vehicle itself (a learned/phrase-level summary, a wider decoder
band) is the next thing to change — a 2,000-step run is not.

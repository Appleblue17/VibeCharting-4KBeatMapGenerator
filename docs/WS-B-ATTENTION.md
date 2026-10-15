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

## Next

1. **Test whether the 0.08 mass is a sink** — extend `probe_context.py` to roll/permute the
   summaries across bars (not just average them). If that is also KL ≈ 0, the decoder neither knows
   nor cares which summary it reads, and more training will not help.
2. If the sink is confirmed, change the *vehicle*: a learned (or phrase-level) summary token instead
   of a mean-pooled one, and/or widen the decoder self-attention band, before spending on a long run.
3. Otherwise, a 2,000-step b12w run to see whether causal use grows with training.
4. Keep the summary-mass target (B1) in the next objective either way: it is free, it reopens a
   provably-dead channel, and it does not regress style.

# WS-D result — v2 (banded cross-attention) works

New implementation in src/vc4k/v2/ (commit e7dec8d): banded cross-attention, audio-only encoder
(no summaries), joint state head, no alignment loss. Two matched 500-step fine-tunes from
dbg_attn_nosum.pt (joint, no summaries), differing only in the cross-attention: v2 banded
(+/-16 tokens) vs v2ctrl dense. Jobs 13096218 / 13096219.

## Quality — v2 is the strongest of the three

audio_alignment_report, 8 held-out charts, T=1.0 (job 13096697):

| model | corr(rows/bar, bar energy) | quiet-bar rows |
|---|---|---|
| human reference | +0.45 | 5.4% |
| **v2 (banded, no align)** | **+0.49** | **5.3%** |
| v2ctrl (dense, no align) | +0.39 | 6.4% |
| joint15 (v1: summaries + dense + align) | +0.44 | 5.9% |

v2 matches the human reference on quiet rows and edges it on correlation. The dense no-align
control is clearly worse, so **the band substitutes for the alignment loss** — it is a better prior
than the supervised attention target was.

Style at T=1.0 (3-song mean) is unchanged: v2 1.23 notes/row / 0.026 jack / 0.731 mask_ent vs
v2ctrl 1.19 / 0.014 / 0.715 and the WS-A joint reference 1.23 / 0.036 / 0.736.

## Cost — the speedup is not there yet

| | v2 | v2ctrl |
|---|---|---|
| 500 steps | 485 s | 448 s |
| val loss | 0.8891 -> 0.8847 | 0.8916 -> 0.8864 |

v2 is ~8% **slower**. The dense control uses PyTorch's fused SDPA; the banded kernel gathers an
expanded window and so materialises windowed K/V, losing the fusion. The O(rows*M) -> O(rows*band)
advantage is asymptotic and only pays on long songs; at ~3,600 memory tokens it does not. Fix:
an offset-accumulation kernel (like attention._encoder_banded) that never materialises the window,
and/or a long-song benchmark.

## Band width

Without the alignment loss the dense control is broader than the align-trained models the band was
sized from: mass within +/-8 tokens 0.909, +/-16 **0.926**, +/-32 0.952, mean distance 4.67 beats
(vs 0.2 beats for align-trained). So cross_band=16 truncates ~7%; style and energy do not notice,
but cross_band=32 is the safer default and should be swept.

## Verdict and next

- **Adopt v2.** It is style-neutral, has the best music-following numbers of the three, and deletes
  the whole summary/alignment machinery.
- **Optimise the banded kernel** before claiming a speed win, then re-benchmark, including on a long
  song where the asymptotics actually differ.
- **Sweep cross_band in {16, 32}** and raise max_enc_tokens once the kernel is cheap.
- Then a full v2 run (formal5) and the Mapperatorinator / playtest comparison.

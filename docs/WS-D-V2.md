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

## Cost — the first kernel was the problem, and the fix is windowed SDPA

The first kernel built each query's window with torch.gather over an expanded (B, H, Lq, M, d)
memory, so it materialised (B, H, Lq, 2W+1, d) twice plus the same-sized multiply temporaries, and it
threw away PyTorch's fused SDPA. scripts/bench_banded_cross.py measured replacements on an A40
(forward+backward, band 32):

| kernel | L=6000 / M=8000 | L=12000 | peak (L=6000) |
|---|---|---|---|
| per-query window gather (old) | OOM (needs 45.8 GiB) | OOM (137 GiB) | 1192 MiB (forward) |
| offset accumulation | 59.5 ms | 62.7 ms | 833 MiB |
| **chunked-union SDPA (shipped)** | **25.0 ms** | **41.4 ms** | **143 MiB** |
| dense, no mask (v2ctrl) | 19.3 ms | 57.4 ms | 74 MiB |

The shipped kernel (attention._window_sdpa) chunks the query rows and runs one fused SDPA per chunk
over the union of that chunk's windows, [min(center) - band, max(center) + band], so no per-query
window is ever built. It is 2.4x faster and 5.8x lighter than offset accumulation, and at L=12000 it
beats unmasked dense attention. A single-row decode step keeps the direct gather
(attention._window_gather), where the per-chunk host sync would dominate.

End-to-end, on one A800 with the same init and seed (job 13097504, whole songs within
max_enc_tokens 12288):

| config | 500 steps | val loss |
|---|---|---|
| v2 band16, new SDPA kernel | 355 s | 0.8891 -> 0.8907 |
| **v2 band32, new SDPA kernel** | **356 s** | 0.8923 -> **0.8795** |
| v2ctrl dense, no band | 339 s | 0.8916 -> 0.8861 |
| v2 band16, old gather kernel (A40, job 13097468) | 460 s | 0.8891 -> 0.8815 |

Two things read out of this. **Band 32 is free**: doubling the window moves the step time by 1 s,
because the chunked union's span is dominated by the chunk length, not the band. And **the band is
not yet faster than dense at these lengths** — the dense control is ~5% quicker because the corpus's
whole-song sequences are short enough that O(L*M) is not the bottleneck, while the band pays the
chunk host syncs. The band's value is headroom, not the current step time: the old kernel OOMs on
the long sequences the new one trains, so the band is what makes a wider window and a larger
max_enc_tokens (12,288 today) affordable, and the microbenchmark has it overtake dense by L=12,000.

## Band width

Without the alignment loss the dense control is broader than the align-trained models the band was
sized from: mass within +/-8 tokens 0.909, +/-16 **0.926**, +/-32 0.952, mean distance 4.67 beats
(vs 0.2 beats for align-trained). cross_band=16 therefore truncates ~7%. On the same-node run above,
band32 also reached the best val loss of the three (0.8795 vs 0.8907 band16 and 0.8861 dense),
consistent with that truncation, at no extra step cost. **cross_band=32 is now the default**
(V2Model, build_model, the trainer CLI and the config fallback); configs/dbg_v2b32.toml records it.

## Verdict and next

- **Adopt v2 with the chunked-union SDPA kernel and cross_band=32.** The band is now cheap and does
  not OOM, and it still deletes the whole summary/alignment machinery.
- Raise max_enc_tokens (12,288 today) now that a long sequence no longer runs out of memory, and
  re-check the length filter's skipped songs.
- Then a full v2 band-32 run (formal5) and the Mapperatorinator / playtest comparison.

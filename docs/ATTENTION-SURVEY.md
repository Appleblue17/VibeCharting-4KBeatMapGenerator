# How translation models supervise cross-attention (and what we should copy)

Context for the ISS-27 fix. Our cross-attention is *hard-supervised* to a narrow Gaussian on the
row's own grid slot, and the target is restricted to the audio tokens, so the per-bar summaries get
exactly zero mass (`docs/STYLE-AUDIT.md` §1). This note records what NMT/ASR normally do.

## The key difference from NMT

In sequence-to-sequence translation the decoder does **not** know the target's position in the
source while it is decoding. Its only way to be accurate is to read the source, so the plain output
cross-entropy already forces cross-attention to become informative (Bahdanau et al. 2015; Vaswani et
al. 2017). Our decoder is given `dec_bar_pos` + `dec_inbar_pos` (ISS-27 `time_embed`), i.e. its
absolute musical position. Supervising attention to that same position therefore teaches a function
of an input the model already has, and gives it no reason to read the audio. That is the circularity
at the root of the current attention collapse.

## What is actually used

1. **No attention supervision (the default).** Transformer, and almost all modern NMT, train
   cross-attention only through the output CE. Attention is **dense over the whole source** and
   alignment is an emergent, soft, often many-to-many distribution. This is the baseline we departed
   from, and it failed here only because of the position leak above, not because the method is weak.
2. **Guided / supervised alignment (soft auxiliary).** The best-known recipes inject external
   alignments (GIZA++/FastAlign) as a *low-weight auxiliary* on the attention distribution:
   Liu et al. 2016 (supervised attention), Cohn et al. 2016 (structural alignment biases), and
   **Garg et al. 2019, "Jointly Learning to Align and Translate with Transformer Models"**, whose
   official fairseq recipe is
   [`examples/joint_alignment_translation`](https://github.com/facebookresearch/fairseq/tree/main/examples/joint_alignment_translation)
   with `--criterion label_smoothed_cross_entropy_with_alignment` and `--load-alignments`
   ([arXiv:1909.02074](https://arxiv.org/abs/1909.02074)). Three properties matter: the target comes
   from an **external aligner**, it is **soft** (not a one-hot spike), and it stays a **side term**
   next to the translation loss. Marian/JoeyNMT have comparable "guided alignment" options.
3. **Monotonic / location-aware attention.** For speech and streaming, alignment is constrained to
   move forward rather than match a fixed target: Raffel et al. 2017 enforce hard/soft monotonic
   alignments, MoChA (Chiu & Raffel, [arXiv:1712.05382](https://arxiv.org/abs/1712.05382)) extends
   it to chunks, and the LAS/CTC-attention line (Graves 2013; Chorowski et al. 2015,
   [NeurIPS 2015](https://proceedings.neurips.cc/paper_files/paper/2015/file/1068c6e4c8051cfd4e9ea8072e3189e2-Paper.pdf))
   computes the energy from **previous attention weights** ("location-based attention"). These are
   regularisers on the *shape* of attention history, not supervision of its value.
4. **Coverage.** Tu et al. 2016 and See et al. 2017 add a penalty that keeps the sum of attention a
   source token has received near 1, fixing over-/under-translation. Applied broadly, this is the
   cleanest way to stop attention fixating on a few keys.
5. **Relative position bias.** Shaw et al. 2018 / T5 add a learned bias by relative source-target
   distance, which makes nearby positions cheaper without masking or pinning anything.

## What this implies for us

- Our loss is an unusual combination: **full weight**, a **spike** (σ = 1.5 audio tokens ≈ 0.25
  beat), a **target on the model's own position**, and a **restriction to a subset of keys** that
  actively drives the summaries to zero. None of the surveyed methods do all four.
- The cheapest fixes that follow the literature are: (a) **renormalise the target over the full
  memory** so the summaries are a legitimate option; (b) **widen σ** (1.5 → 6–10 tokens) so it is a
  soft prior, not a lock; (c) **decay or drop the term after warm-up**, the way guided alignment is
  treated as a scaffold; (d) if a value target is kept, source it from an **external aligner**
  (here: a cheap onset detector) rather than the row's own coordinate.
- A coverage/monotonic term (3–4) is the natural replacement once the spike is removed: it keeps the
  alignment well-behaved without specifying which slot is correct.
- The deepest fix is to **break the position leak** — drop or weaken `dec_inbar_pos` on the query
  (keeping only the coarse bar index) so the decoder has to read the audio to place fine rows. This
  is what makes plain CE work in NMT.

## Sources

- Garg et al. 2019 / fairseq guided alignment: [fairseq example](https://github.com/facebookresearch/fairseq/tree/main/examples/joint_alignment_translation), [arXiv:1909.02074](https://arxiv.org/abs/1909.02074)
- Word-alignment tutorial (history, GIZA++ and neural aligners): [arXiv:2212.00138](https://arxiv.org/abs/2212.00138)
- MoChA: [arXiv:1712.05382](https://arxiv.org/abs/1712.05382); LAS: [Chorowski et al. 2015](https://proceedings.neurips.cc/paper_files/paper/2015/file/1068c6e4c8051cfd4e9ea8072e3189e2-Paper.pdf)

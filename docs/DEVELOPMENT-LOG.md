# Development Log

> Running record of key decisions, problems encountered, and temporary TODOs, as required by
> `AGENT-WORKFLOW.md`. Not a changelog: for shipped changes see `CHANGELOG.md`.

## Design round — token & position representation

**Context.** Settled the output/tokenizer design before writing `ARCHITECTURE.md`. Goal was to
depart from GOCT on three axes (audio front-end, longer context, musical position) without
over-engineering Stage 1.

**Key findings (verified from source, not assumed).**

- osu's `.osu` `[TimingPoints]` carries `meter` (beats per measure, integer, not restricted to
  powers of two), so BPM/offset/meter are *given* at train and test time — we never infer them.
- GOCT's parser reads `meter` and computes `(bar, position-in-bar, beat phase)` correctly
  (`osutoddc.py:112,239,246`), then **discards it**: the encoder in use emits only beat/time/action
  tokens, and `bar_token = 177` is dead code.
- **Terminology correction (added after review).** "1/48" is ambiguous and the two readings differ by 4×. **1/48 of a beat** = 48 positions/beat (GOCT, ITGPT) and **does** represent 32nds; **1/48 of a whole note** = 12 positions/beat (FIGARO/REMI+) and represents 16ths/triplets/24ths but **not** 32nds (they land at 1.5 positions). An earlier draft conflated the two.
- Recommended grid: **48 positions per beat** (GOCT-aligned), so 32nds are exact; pending confirmation.

**Decision.** Adopt a bar-relative metric grid at `R` positions per beat (**recommended `R = 48`**, pending confirmation) with a `{BAR_n, POS_p, EOS}` discrete
head plus 4 per-key state heads over `{none, tap, hold-head, hold-body, hold-tail}`. `TS` is input
conditioning. Sparse autoregressive emission for Stage 1, with the placement head kept swappable for
a one-shot bipartite variant. Full spec: `LITERATURE-REVIEW.md` §7.

**Open.** See `LITERATURE-REVIEW.md` §7.6 and `ARCHITECTURE.md` §11.

**Next.** Stage 0: reproduce GOCT. In parallel, run the subdivision-frequency analysis on the raw
corpus (decides the 32nd-note question).

## Design round — context strategy

**Decision.** A **sliding window of 8 bars** with overlap, sized in **bars rather than seconds**. Flat
encoder over beat-aligned features + a multi-rate conv stem (no hierarchy at this size). Continuity
across windows via overlap plus a bounded decoder prefix of previous rows.

**Rationale.**

- Bars align with musical structure and keep the musical context per sample constant across tempo and
  meter: with beat-aligned frames, frames per bar = `48 × meter`.
- 8 bars of 4/4 = 32 beats = 1536 frames at 1/48 resolution ≈ 384 tokens after a 4× conv stem —
  comfortably affordable for a flat encoder.
- 8 bars is also ITGPT's Level-4 chunk (`C4 = 32 beats`), a validated scale.

**Rejected (for now).** The ITGPT-style hierarchical encoder (beat → bar → phrase → global): its
payoff is at much longer contexts (>16–32 bars) and the added complexity is not justified at 8 bars.

**Open.** Ablate 8 vs 16 bars.

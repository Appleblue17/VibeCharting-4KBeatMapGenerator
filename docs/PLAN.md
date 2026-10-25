# Plan: clean v3 + plan head

Status: v4a and v4a.1 *did* train the decoder jointly, but their plan paths were either
zero-initialised dead (v4a) or too weak and one-sided (v4a.1). v4a.4 was head-only by design and is
the current head artifact; v4a.5's run is invalid; v4a.6 was abandoned. None of these is a clean
joint training with a working plan path. The next step is that clean experiment, not a new
mechanism. Version status: [VERSIONS.md](VERSIONS.md); failure details: [ISSUE-V4.md](ISSUE-V4.md).

## 1. Current model

- Backbone: v3 (`v3.pt`), 13,688,692 parameters, `V2Model`: d_model 256, 6+6 layers, nhead 4,
  RoPE, banded self-attention (band 16), banded cross-attention (`cross_band=128`), joint 5^4
  state head, whole-song decode.
- Plan head: 8-bar windows, three channels (rows/bar, events/row, hold fraction). Events =
  tap + hold-head + hold-tail; `HOLD_BODY` is excluded.
- `v4a4_planlevel_events.pt` is v3 + a head-only-trained plan head. The **head** is current; it
  is not a coupled model, because the decoder was frozen while the head was trained.

## 2. What is settled

- The plan is per 8-bar window; the second channel is events/row.
- The head is learnable: rows/bar error ~8.9%, events/row ~9.6%, window r .83/.74 on frozen v3
  features.
- Training-side only: no controller, no inference-time count adjustment, no style conditioning.

## 3. Next step: train v3 + plan head together

v4a and v4a.1 trained the decoder jointly, but the plan path was dead or too weak; v4a.4 was
head-only. The clean experiment is a joint training with a path that is live from step 0:

1. Start from `v3.pt`. Train the plan head and the decoder **together** (no frozen stage, no
   head-only run). The v4a.4 head weights can initialise the head; they are not a coupled model.
2. Give the decoder one simple conditioning path. Two candidates, to be compared in a short
   controlled run rather than decided in advance:
   - a per-window plan embedding added to the decoder input, with a trainable projection (not
     zero-initialised);
   - a logit bias with a learnable scale, trained from step 0.
3. Loss: the existing CE (struct/pos/joint-state) plus the plan window Huber; optionally the
   chart-level loss. No centring, no blend, no budget feature.
4. Train on the whole-song examples, 300-1000 charts, short runs first. Hold out the 30-song set.
5. Measure two things before anything else:
   - **causality** - does changing the plan change the output? Compare predicted, zero, rolled,
     and oracle; `rolled` must differ from `predicted`.
   - **level** - do the produced rows/bar and events/row track the plan and the human profile on
     the 30-song set?

If the joint training still ignores the plan, the next question is *why* (teacher-forced prefix
reveals the level, plan path has no gradient, capacity), not a new mechanism.

## 4. Open interface decision

The only design choice in the clean base is how the plan reaches the decoder. It should be decided
by the controlled comparison above, not by the failed v4a/v4a.1 history. Both candidates are one
linear path; neither is "flashy".

## 5. Acceptance gates

1. **Causal**: predicted/rolled/zero/oracle intervention changes the output, with `rolled`
   clearly different from `predicted`.
2. **Level**: produced rows/bar within ~10% of the plan per song; per-window correlation better
   than v3 (mean r 0.571).
3. **No regression**: star signed <= +0.3, abs <= 0.95, slope <= 1.3; `ident_run` and one-hand
   runs inside the human band.
4. **No collapse**: notes, rows/bar, cells/row inside the human interquartile range.

## 6. Non-goals (for now)

- No inference-side controller, post-hoc density scaling, or plan intervention at generation.
- No style conditioning or latent steering.
- No budget-conditioned struct head; that was a hypothesis derived from the failed additive-bias
  analysis and is not adopted.
- No unlikelihood training (v4b) before the clean base is measured.


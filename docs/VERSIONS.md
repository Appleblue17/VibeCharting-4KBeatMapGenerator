# Versions

Registry of every model version, its status, and why. This is the lookup table for "is this
checkpoint usable?"; the issue record for a failure is linked where one exists.

## Status legend

| Status | Meaning |
|---|---|
| **Current** | Recommended for its purpose today. |
| **Head artifact** | A trained component, not a coupled generator. Use only as an initialisation. |
| **Deprecated** | Valid evidence, but the interface/regime is superseded; do not train or generate with it. |
| **Abandoned** | Experiment stopped; no usable result or checkpoint. |
| **Invalid** | Run is unusable because of a code bug (fix status noted). |
| **Evidence only** | Produced a measurement/diagnosis, not a model. |
| **Archived** | Historical baseline, superseded. |

## Registry

| Version | Date | Git ref | Checkpoint | Status | What it is / why |
|---|---|---|---|---|---|
| **v1.0 (v3)** | 2026-10-23 | `bf971e8` | **`v3.pt`** | **Current** | RoPE, 6+6, cross-band 128, difficulty reweight. The recommended generator. |
| v4a.4 (events) | 2026-10-25 | uncommitted | `v4a4_planlevel_events.pt` | **Head artifact** | 8-bar plan head trained on frozen v3. Current head; not a coupled model. |
| v4a.6 (blend) | 2026-10-25 | uncommitted | none | **Abandoned** | Target-rate blend / direct role; deleted. |
| v4a.5 (DAgger) | 2026-10-25 | uncommitted | `v4a5_selfprefix*.pt` | **Invalid** | Self-prefix run with two code bugs; code fixed, run discarded. |
| v4a.3 | 2026-10-23 | `f9727d7` | `v4a_plan.pt` snapshots | **Evidence only** | Count diagnostics, struct-bias control, self-prefix probe. |
| v4a.1 | 2026-10-23 | `1b03e23` | `v4a1_*` | **Deprecated** | Logit bias + joint training. Valid evidence: bias active but too weak (ISS-V4-02). |
| v4a | 2026-10-23 | `2536347` | `v4a_plan.pt` | **Deprecated** | Hidden injection + joint training. Valid evidence: path dead (ISS-V4-01). |
| v0.5 (formal5 + ft1500) | 2026-10-19 | `v0.5-formal5-ft1500` | `ft_f5_step001500.pt`, `formal5.pt` | **Archived** | Joint state head, banded cross-attn v2, whole-song. v3 warm start. |
| v0.4 (formal4) | 2026-10-14 | `v0.4-formal4-hold-guard` | `formal4_15000.pt` | **Archived** | Hold guard, `.osz`, lazer v128. |
| v0.3 (formal3) | 2026-10-12 | `v0.3-formal3-alignment` | `formal3.pt` | **Archived** | Supervised cross-attention alignment, time embedding. |
| v0.2 (formal2) | 2026-10-11 | `v0.2-formal2-baseline` | `formal2.pt` | **Archived** | Whole-song, banded self-attention, KV cache. |
| v0.1 (initial) | 2026-10 | - | - | **Archived** | Stage 0 GOCT, tokenizer, audio front-end, first model. |

## What to use

- **Generation:** `v3.pt` only.
- **Plan head initialisation:** `v4a4_planlevel_events.pt`. It is a head, not a generator; the
  decoder in that checkpoint was frozen.
- **Do not use:** `v4a_plan.pt` (hidden path dead), `v4a1_*` (bias too weak),
  `v4a5_selfprefix*.pt` (invalid run), any v4a.6 artifact (none kept).

## Version details

### v4a (deprecated interface)
Plan profile + zero-initialised hidden projection, 3000-step joint fine-tune. The projection never
left zero; the plan was inert. Evidence: ISS-V4-01. Do not resume this interface.

### v4a.1 (deprecated interface)
Logit-aligned bias, one scale per channel, joint training. Causally active but one-sided and too
weak on the v3 decoder. Evidence: ISS-V4-02.

### v4a.3 (evidence only)
Diagnostics: count control, struct-bias control, self-prefix probe. No model was accepted from this
round.

### v4a.4 (current head)
Head-only calibration on frozen v3: window Huber + chart-level loss, events target. Rows/bar error
8.9%, events/row 9.6%, window r 0.831/0.737. The head is the current artifact; the decoder must be
trained with it for a coupled model.

### v4a.5 (invalid)
DAgger / self-prefix fine-tune. Two bugs invalidated the run: the state CE was divided by T instead
of `COLUMNS`, and the teacher-forced half had no plan. Fixed; the run was discarded (ISS-V4-04).

### v4a.6 (abandoned)
Target-rate blend and direct-role decode. Deleted: it did not realise the plan rate and was a
diagnostic, not a design.


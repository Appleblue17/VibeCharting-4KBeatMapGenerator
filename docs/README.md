# Documentation index

One entry point for the docs. Start with the **current state** row if you just want to run the
model; the reference docs below it are stable, and the logs are historical records.

| Doc | Role | Status |
|---|---|---|
| [MODEL-CARD.md](MODEL-CARD.md) | Recommended checkpoint, generation recipe, metrics, limitations | **Current** |
| [ABLATIONS.md](ABLATIONS.md) | What each training/data ablation did and what it means | **Current** |
| [COMPARISON.md](COMPARISON.md) | Head-to-head vs Mapperatorinator on 30 held-out charts | **Current** |
| [PLAYTEST.md](PLAYTEST.md) | Subjective 5-song blind playtest, decoded | **Current** |
| [STYLE-AUDIT.md](STYLE-AUDIT.md) | Measured causes of the messy/jack-y/plain complaints (attention, chord entropy, rhythm) | **Current** |
| [PLAN-STYLE-FIXES.md](PLAN-STYLE-FIXES.md) | Branch plan and acceptance contract for the joint state head / attention / onset work | **Current** |
| [PLAN-V3.md](PLAN-V3.md) | v3 plan: RoPE, 6+6 layers, wide cross-attention, flattened difficulty reweight | **Current** |
| [ISSUE-PLAN-UL.md](ISSUE-PLAN-UL.md) | Investigation, literature and maths behind the v4 fixes (difficulty drift, repetition loops) | **Current** |
| [PLAN-V4.md](PLAN-V4.md) | v4a: windowed plan profile; sweep result, formal run and audit in progress | **Current** |
| [WS-A-JOINT-STATE.md](WS-A-JOINT-STATE.md) | Result: paired joint-vs-independent state-head ablation | **Current** |
| [WS-B-ATTENTION.md](WS-B-ATTENTION.md) | Result: summary-attention target reopens the channel; use is not yet causal | **Current** |
| [WS-D-V2.md](WS-D-V2.md) | Result: v2 banded cross-attention works (best energy corr); chunked-union SDPA kernel, cross_band=32 | **Current** |
| [V2-STYLE-REGRESSION.md](V2-STYLE-REGRESSION.md) | Playtest follow-up: pair-chord alternation abuse and its density collapse | **Current** |
| [ATTENTION-SURVEY.md](ATTENTION-SURVEY.md) | How NMT/ASR supervise cross-attention, and what to copy for the ISS-27 fix | Reference |
| [MAPPERATORINATOR.md](MAPPERATORINATOR.md) | How to set up and run Mapperatorinator for the comparison | Reference |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Model and pipeline design (sections cited by the code) | Reference |
| [LITERATURE-REVIEW.md](LITERATURE-REVIEW.md) | Prior art and the authoritative tokenizer spec (section 7) | Reference |
| [SERVER-READINESS.md](SERVER-READINESS.md) | Cluster setup, blockers, pre-run checklist | Reference |
| [HPC.md](HPC.md) | Slurm partitions, accounts, jobs | Reference |
| [GOCT-INFERENCE.md](GOCT-INFERENCE.md) | How to run the Stage 0 GOCT baseline (separate env) | Reference |
| [AGENT-WORKFLOW.md](AGENT-WORKFLOW.md) | Working conventions for agents on this repo | Reference |
| [CHANGELOG.md](CHANGELOG.md) | Older milestone changelog | Historical |
| [DEVELOPMENT-LOG.md](DEVELOPMENT-LOG.md) | Detailed chronological development log | Historical |
| [ISSUE-RECORD.md](ISSUE-RECORD.md) | Numbered issue records and resolutions | Historical |
| [LITERATURE-NOTES.md](LITERATURE-NOTES.md) | Raw reading notes behind the review | Historical |

## How the logs relate

- **ISSUE-RECORD.md** is the canonical numbered history (ISS-xx); code comments cite it.
- **DEVELOPMENT-LOG.md** is the prose history; older docs cite its sections.
- The operational HPC journal lives outside the repo at data/hpc/STATUS.md (git-ignored): it is the
  append-only, timestamped record of every run, and **ABLATIONS.md** is its curated synthesis.

## Conventions

- Numbers in **MODEL-CARD.md** and **ABLATIONS.md** are the ones with explicit sample sizes; the
  logs contain earlier, smaller-sample numbers that later runs superseded.
- Method names in code comments (for example _pick_next_marginal) map to issues in ISSUE-RECORD.md.
- Nothing in this repo is pushed to GitHub; commits are local by instruction.

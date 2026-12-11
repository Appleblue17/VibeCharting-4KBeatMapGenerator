# Documentation index

Start with the model card to generate, the architecture for the model, or the v5 evaluation for
the numbers. The v5 design/experiment log and the v4/v7 archive are linked below.

## Current model and product

| Doc | Role |
| --- | --- |
| [MODEL-CARD.md](MODEL-CARD.md) | recommended checkpoint, generation commands, benchmark, limitations |
| [ARCHITECTURE.md](ARCHITECTURE.md) | v5 model, style/plan conditioning, training, inference |
| [PLAN.md](PLAN.md) | project state, open work, report/paper plan |
| [REPORT-OUTLINE.md](REPORT-OUTLINE.md) | current report outline: RQ, story, contributions, experiments |
| [BLIND-TEST-QUESTIONNAIRE.md](BLIND-TEST-QUESTIONNAIRE.md) | single-rater pilot questionnaire template |
| [BLIND-TEST-PACKAGE.md](BLIND-TEST-PACKAGE.md) | package layout and pilot instructions |
| [REMAINING-EXPERIMENTS.md](REMAINING-EXPERIMENTS.md) | post-blind-test experiment queue and priorities |
| [VERSIONS.md](VERSIONS.md) | every version, status, checkpoint, why |
| [MODELS.md](MODELS.md) | checkpoint backup manifest and checksums |
| [TOKENIZER.md](TOKENIZER.md) | grid, rows, key states, v5 window-plan channels |
| [v5/EVALUATION.md](v5/EVALUATION.md) | consolidated held-out, MSD, style and repair numbers |
| [PRODUCT.md](PRODUCT.md) | CLI, web panel, two input modes, limits |
| [HPC.md](HPC.md) | cluster runbook |
| [AGENT-WORKFLOW.md](AGENT-WORKFLOW.md) | working conventions |

## Research records

| Doc | Role |
| --- | --- |
| [v5/PLAN.md](v5/PLAN.md) | v5 design proposal; deviations from the implementation are noted at the top |
| [v5/EXPERIMENTS.md](v5/EXPERIMENTS.md) | full v5 training/eval log, including the failed stage 3 |
| [v7/PLAN.md](v7/PLAN.md), [v7/RESULTS.md](v7/RESULTS.md) | 8k / 8D style experiment and negative result |
| [v7/EVAL15B.md](v7/EVAL15B.md) | second held-out split and v7 anomaly-song comparison |
| [v7/GAP-STATS.md](v7/GAP-STATS.md) | human same-column gap statistics used by the repair |
| [v4/PLAN.md](v4/PLAN.md), [v4/EVALUATION.md](v4/EVALUATION.md), [v4/ISSUE-V4.md](v4/ISSUE-V4.md) | v4 plan-head line, failure analysis and historical eval |
| [CHANGELOG.md](CHANGELOG.md) | version history |
| [literature/](literature/) | paper notes and literature review draft |

## Historical code

`archive/` holds retired v1/v2 configs and scripts. `goct/` is the Stage 0 reproduction and is not
part of the current model.

# Documentation index

Start with the model card if you want to generate; the plan and issue records are the current
research state.

| Doc | Role |
| --- | --- |
| [MODEL-CARD.md](MODEL-CARD.md) | recommended checkpoint, generation command, metrics, limitations |
| [ARCHITECTURE.md](ARCHITECTURE.md) | current v3 model, tokenizer, training, inference |
| [TOKENIZER.md](TOKENIZER.md) | grid, rows, key states, plan channels |
| [PLAN.md](PLAN.md) | clean v3 + plan head; next experiment and gates |
| [v5/PLAN.md](v5/PLAN.md) | style-conditioned + window-plan v5 architecture, training stages, gates |
| [ISSUE-V4.md](ISSUE-V4.md) | what was tried in v4 and why the coupling failed |
| [EVALUATION.md](EVALUATION.md) | 30-song numbers and plan/DAgger diagnostics |
| [ISSUE-RECORD.md](ISSUE-RECORD.md) | historical v1-v3 issues and resolutions |
| [VERSIONS.md](VERSIONS.md) | every version, status, checkpoint, why |
| [CHANGELOG.md](CHANGELOG.md) | version history |
| [HPC.md](HPC.md) | cluster runbook |
| [AGENT-WORKFLOW.md](AGENT-WORKFLOW.md) | working conventions |
| [literature/](literature/) | papers and reading notes (for later writing, not the current design) |

`archive/` holds retired v1/v2 configs and scripts. `goct/` is the old Stage 0 reproduction and is
not part of the current model.

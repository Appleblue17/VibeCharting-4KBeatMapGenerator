# Agent Workflow Guidelines

> This document is aimed at AI agents assisting with this project. It defines the workflow, code conventions, documentation updates, and reporting requirements to follow when working on the project.

## Workflow

1. **Docs first, but verify them**: after proposing a new approach or changing an established design, update the relevant documentation *before* changing code — especially `ARCHITECTURE.md`. Treat existing docs as hypotheses: before trusting one, check it against the current code, checkpoint and `VERSIONS.md`.

2. **Understand the requirements**: before starting any development work, read the relevant docs (README, ARCHITECTURE, current module description) and confirm you understand the goal and the boundaries.
3. **Test-driven**: where testing is warranted, write the test cases before (or together with) the code.
4. **Design before coding**: before writing code, state the baseline version, the mechanism and *why it should work*, the expected inputs/outputs, the causal gate, the run cost, and wait for confirmation before starting.
5. **Record while developing**: record key decisions and problems in the issue record that owns the area (`ISSUE-RECORD.md` for v1-v3, `ISSUE-V4.md` for v4). A new model version also gets an entry in `VERSIONS.md` with its status.
6. **Commit code**: commit after completing a small, verifiable step. The commit message should clearly describe the change.

## Cautions

- **Do not perform Git operations automatically**: such as `git add`, `git commit`, `git push`. Ask the developer for confirmation first.
- **Do not perform system-level operations automatically**: such as installing software or changing system configuration. These should be handled in the Dockerfile or an explicitly designated script.
- **Communicate uncertainty promptly**: when requirements or technology choices are unclear, ask first; do not assume.
- **State the version and status** in every design discussion and progress report; "the model" is not enough when several versions exist.
- **Do not run an experiment to resolve a documentation or design ambiguity** unless the user asked for it; propose it with cost and gate instead.
- **Keep the code simple**: do not over-engineer. Readability and working code are the primary goals.
- **Deliver after testing**: when reporting development progress, state which tests you ran and their results.
- **Keep documentation fresh and in sync**: any change to design, interfaces, or data structures must be accompanied by a documentation update. Documentation is the bridge for communication; keeping it accurate matters.

## Hard rules

These are not style preferences. Each one comes from a concrete failure in the v4 line; breaking one
is how this project wasted runs.

1. **Verify the baseline before designing anything.** Name the exact version, checkpoint, training
   regime and commit. Read `VERSIONS.md`. If the baseline is deprecated, abandoned, invalid or a
   head-only artifact, say so and stop; do not build the next step on it.
2. **Never add a mechanism to compensate for a broken base.** If the plan path is dead or the run is
   buggy, fix the base or restart from the last good one. A new feature on top of a failure
   ("budget head", "blend", "extra loss") is not a diagnosis.
3. **Do not generalise across versions or regimes.** "v4a and v4a.1 trained jointly but their
   interfaces failed" is not "all v4 was on the wrong base". Name the version and the regime; if a
   claim was too broad, retract it in the issue record instead of arguing.
4. **Label every result.** *Bug* (invalid), *directional* (few steps/songs, no control),
   *verified* (causal, adequate sample). Never promote a directional or invalid result into a design
   decision, and never report invalid-run numbers as a result.
5. **Conditioning needs a causal gate.** A head predicting a statistic is not evidence the decoder
   uses it. Require an intervention (predicted / zero / rolled / oracle) plus a matched no-condition
   control before claiming the condition works.
6. **The clean base is trained and measured before any new mechanism.** State what the base is, train
   it end to end, and measure the gate. Do not run "diagnostic" variants of a mechanism that has not
   passed its base gate.
7. **No unrequested experiments.** When asked to review, clean, or fix, do exactly that. Propose any
   extra run with its cost, sample size and success criterion, and wait for approval.
8. **Version discipline.** Every model version has a status in `VERSIONS.md` (current, head artifact,
   deprecated, abandoned, invalid, evidence only, archived) and the reason. A head-only checkpoint is
   a component, never "the model".
9. **Docs are part of the change.** Deleting or changing a design means updating the index, the
   current plan, the version registry and the issue record in the same change. Stale docs caused
   wrong designs here; fix them immediately.
10. **No compatibility tax.** Do not keep dead flags, paths or checkpoints "for compatibility" unless
    the user asks. Archive with permission; keep the live surface small.
11. **Explain the mechanism from first principles before implementing it.** Write the derivation, why
    it should work, and its failure modes. A formula without a causal explanation is not a design.
12. **Report honestly.** State the tests run, what is verified, what is directional and what is
    unverified. Do not claim "works" from an inference-only or buggy run.
13. **Discuss before implementing.** Whenever you propose a new mechanism, interface or design decision, write it down and explain the core idea to the user. Do not invent a new mechanism and implement silently.

### Pre-experiment checklist

Before submitting any run:

- Baseline version and status checked in `VERSIONS.md`.
- The bug that invalidated the previous run is fixed and pinned by a test.
- The experiment answers one question, with a stated causal or level gate.
- The sample size, seeds, steps and cost are written down.
- The run was requested, or approval was given after stating the cost.

Hints about submission:
- For short jobs (<30min), submit to the DEBUG job queue. DEBUG queue is free and has a 30-minute walltime limit. Use DEBUG for testing new code, small experiments, or debugging.
- For long jobs (>30min), submit to the NORMAL job queue (A800/A40). Do not split a long job into multiple short jobs and submit them to DEBUG. Use NORMAL for production runs, large experiments, or long-running jobs.
- You can setup a watcher to monitor the job queue if you believe the job will finish soon. If it keeps queuing or will take a long time, you can instead notify the user, in which case the user will ping you when the job is done.

## Development process

### Standard workflow

```
1. Read the relevant docs and check VERSIONS.md
   │
2. Write test cases (unit / integration tests)
   │
3. Implement the feature
   │
4. Run the tests and make sure they pass
   │
5. Update the relevant docs (if changed)
   │
6. Report progress
   │
7. Ask for the user's confirmation, then commit (git commit)
```

### Code conventions

- Python 3.11+, `from __future__ import annotations`, 4-space indent, ~100-column lines.
- Type hints on public functions; docstrings explain *why*, not what the code already says.
- Shared logic lives in `src/vc4k/`; `scripts/` entry points stay thin. Reuse helpers
  (e.g. `src/vc4k/samples.py`) instead of copying them between scripts.
- Keep Stage 0 separate: our code must never import `goct`; `goct` may import `vc4k`.
- Prefer small, readable functions over clever abstractions. No system packages: propose a
  Dockerfile or a setup script instead.
- New behaviour gets a test under `tests/` (or `goct/tests/`); run
  `.venv/bin/python -m pytest -q` before reporting.

### Git commit conventions

```
<type>(<scope>): <subject>

[optional body]

[optional footer]
```

**type**:
- `feat`: new feature
- `fix`: bug fix
- `docs`: documentation update
- `test`: test-related
- `refactor`: refactor
- `chore`: build / tooling configuration

Commit messages are written in English, concisely describing the change.

**Example**: `feat(audio): add support for tempo change in beatmap generation`

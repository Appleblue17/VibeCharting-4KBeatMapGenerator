# Agent Workflow Guidelines

> This document is aimed at AI agents assisting with this project. It defines the workflow, code conventions, documentation updates, and reporting requirements to follow when working on the project.

## Workflow

1. **Docs first**: after proposing a new approach or changing an established design, update the relevant documentation *before* changing code — especially `ARCHITECTURE.md`.
2. **Understand the requirements**: before starting any development work, read the relevant docs (README, ARCHITECTURE, current module description) and confirm you understand the goal and the boundaries.
3. **Test-driven**: where testing is warranted, write the test cases before (or together with) the code.
4. **Design before coding**: before writing code, state the plan (what to do, how, expected inputs/outputs) and wait for confirmation before starting.
5. **Record while developing**: record key decisions, problems encountered, and temporary TODOs in `DEVELOPMENT-LOG.md` as you go.
6. **Commit code**: commit after completing a small, verifiable step. The commit message should clearly describe the change.

## Cautions

- **Do not perform Git operations automatically**: such as `git add`, `git commit`, `git push`. Ask the developer for confirmation first.
- **Do not perform system-level operations automatically**: such as installing software or changing system configuration. These should be handled in the Dockerfile or an explicitly designated script.
- **Communicate uncertainty promptly**: when requirements or technology choices are unclear, ask first; do not assume.
- **Keep the code simple**: do not over-engineer. Readability and working code are the primary goals.
- **Deliver after testing**: when reporting development progress, state which tests you ran and their results.
- **Keep documentation fresh and in sync**: any change to design, interfaces, or data structures must be accompanied by a documentation update. Documentation is the bridge for communication; keeping it accurate matters.

## Development process

### Standard workflow

```
1. Read the relevant docs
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

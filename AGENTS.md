# Agent instructions

## Python tooling

Prefer `uv` for Python environments, dependencies, tools, and scripts. Use another tool only when `uv` is unavailable or unsuitable.

## Python quality

Annotate new and changed Python interfaces. Rely on static types for internal contracts and validate external inputs, third-party data, and value constraints at runtime. Reuse validation logic and named defaults. Explain the rationale for non-obvious thresholds. Use descriptive names and focused functions. Reserve comments for intent and constraints the code cannot express.

Every PR must pass mypy and the full automated test suite described in [CONTRIBUTING.md](CONTRIBUTING.md#python-checks). Establish a passing baseline before refactoring and add regression coverage for untested behavior. Do not weaken tests or add blanket type suppressions.

## Minimal pull requests

Every PR must contain the smallest complete change needed for its stated purpose. Keep each PR focused on one task and split independent work into separate PRs. Reuse existing code and conventions. Avoid unrelated cleanup, speculative abstractions, unnecessary dependencies, duplicate documentation, and generated data or reports unless required by the task. Keep tests and documentation proportional to the change without dropping necessary correctness checks or reproducibility files. Before opening a PR, review the entire diff and remove anything that does not directly support the task.

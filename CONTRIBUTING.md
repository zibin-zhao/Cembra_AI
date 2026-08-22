# Contributing

This is a curated public research interface rather than the primary research
workspace. Contributions should improve documentation, validation
contracts, tests, or security without exposing confidential implementation or
data.

## Workflow

1. Open an issue describing the proposed public-safe change.
2. Create a short-lived branch from `main`.
3. Add or update tests when behavior changes.
4. Run `pytest -q` and the repository policy check.
5. Confirm that no protected data, exact private metrics, checkpoints, local
   paths, presentations, or confidential artifacts are included.
6. Open a focused pull request describing the research value and disclosure risk.

All contributions remain subject to the evaluation-only license.

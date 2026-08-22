# Cembra Bio — Universal Genomic Transfer Models

**Universal genomic transfer-model research, with variant prioritization as the current reference application**

[![CI](https://github.com/zibin-zhao/cembra-bio/actions/workflows/ci.yml/badge.svg)](https://github.com/zibin-zhao/cembra-bio/actions/workflows/ci.yml)
[![CodeQL](https://github.com/zibin-zhao/cembra-bio/actions/workflows/codeql.yml/badge.svg)](https://github.com/zibin-zhao/cembra-bio/actions/workflows/codeql.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![License](https://img.shields.io/badge/license-evaluation%20only-8B1E3F)

> Cembra Bio is a reproducibility-first research framework for testing how
> genomic representations transfer across biological prediction tasks.
> “Universal” describes the model interface and research direction; it does
> not claim that one released model has already been validated across diseases.

![Cembra Bio reference application: human genetic evidence to audit-ready candidate prioritization](docs/images/overview.png)

## Start here

- Documentation index: [`docs/README.md`](docs/README.md)
- Platform orientation: [`PLATFORM_OVERVIEW.md`](PLATFORM_OVERVIEW.md)
- Architecture and extension points: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Install and verify: [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md)
- Evidence standards: [`docs/EVIDENCE_GOVERNANCE.md`](docs/EVIDENCE_GOVERNANCE.md)
- Public research boundary: [`docs/PUBLIC_RESEARCH_BOUNDARY.md`](docs/PUBLIC_RESEARCH_BOUNDARY.md)

## What this repository is

The public package exposes small, reusable contracts for three hard parts of
transfer-model research:

1. **Matched comparisons** keep architecture, candidate view, data split,
   objective, and optimizer budget fixed while initialization lineage changes.
2. **Dependency-aware evaluation** treats correlated biological observations
   as governed components instead of pretending every row is independent.
3. **Artifact integrity** binds outputs to paths, byte counts, and SHA-256
   digests and fails closed when an artifact changes.

The full research system additionally handles data harmonization, genomic
representations, task-specific heads, out-of-fold prediction, and evidence
reconstruction. Protected data, model weights, operational settings, and
internal results are not included in this public repository.

## What “universal” means

Cembra Bio separates the parts that should vary from the parts that should stay
fixed:

| Layer | Varies by application | Stable contract |
|---|---|---|
| Biological task | phenotype, cohort, target definition | explicit task and provenance identity |
| Input context | sequence window, annotations, evidence sources | versioned candidate view |
| Representation | pretrained, target-blind, or randomized backbone | initialization lineage receipt |
| Prediction head | ranking or distributional objective | matched training budget |
| Evaluation | task-appropriate metric | dependency-safe folds and committed predictions |

This design allows new genomic backbones and biological tasks to be tested
without silently changing the comparison or evidence standard.

## Current reference application

The current internal reference application is **osteoarthritis variant
prioritization** from fine-mapped human genetic evidence and genomic context.
It is a case study for the framework, not the definition of the framework and
not evidence of cross-disease generalization.

The public repository makes **no clinical, diagnostic, or deployment-efficacy
claim**. Independent cohort validation and biological follow-up remain required
before stronger claims can be considered.

![Cembra Bio reference architecture](docs/images/architecture.svg)

## Evidence standards

- Data, folds, metrics, comparison roles, and decision criteria are fixed before
  result interpretation whenever the design permits.
- Transfer and scratch comparisons are matched on downstream conditions.
- Raw predictions and manifests are retained so metrics can be reconstructed.
- Negative outcomes remain part of the evidence record.
- Claims are limited to the validation level actually reached.

These controls reduce leakage and selection risk; they do not make scientific
bias impossible. See [`docs/EVIDENCE_GOVERNANCE.md`](docs/EVIDENCE_GOVERNANCE.md).

## Public package

The installable namespace is `cembra_bio`:

```python
from cembra_bio import ExperimentContract, ModelArm, validate_matched_comparison
```

It contains representative validation primitives, not a downloadable universal
model checkpoint or the private training system.

## Quick verification

```bash
git clone https://github.com/zibin-zhao/cembra-bio.git
cd cembra-bio
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

The public tests are CPU-only and do not download genetics data, contact
external services, or require a GPU.

## Repository map

| Path | Purpose |
|---|---|
| `src/cembra_bio/` | Public experiment contracts, metrics, and artifact-integrity utilities |
| `tests/` | Deterministic tests for matched comparison and fail-closed behavior |
| `docs/` | Documentation index, architecture, onboarding, evidence governance, and disclosure boundaries |
| `.github/workflows/` | CI, repository policy checks, and CodeQL |
| `PLATFORM_OVERVIEW.md` | Plain-language platform and research roadmap |

## Contributing and license

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the public contribution workflow.
Cembra Bio is research software, not a medical device. The repository is
publicly inspectable but is **not open source**; the evaluation-only terms in
[`LICENSE`](LICENSE) remain in force.

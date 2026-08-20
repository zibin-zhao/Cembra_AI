# Cembra AI

**Evidence-governed genomic variant prioritization for osteoarthritis research**

[![CI](https://github.com/zibin-zhao/Cembra_AI/actions/workflows/ci.yml/badge.svg)](https://github.com/zibin-zhao/Cembra_AI/actions/workflows/ci.yml)
[![CodeQL](https://github.com/zibin-zhao/Cembra_AI/actions/workflows/codeql.yml/badge.svg)](https://github.com/zibin-zhao/Cembra_AI/actions/workflows/codeql.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![License](https://img.shields.io/badge/license-evaluation%20only-8B1E3F)

> **Public technical diligence edition.** This repository explains the system
> architecture, validation discipline, and representative engineering patterns.
> Proprietary model implementations, exact performance results, model weights,
> protected datasets, and operational parameter locks are intentionally excluded.

![Cembra AI overview: human genetic evidence to audit-ready candidate prioritization](docs/images/overview.png)

## Start here

- Investors and diligence reviewers: [`VC_REVIEW.md`](VC_REVIEW.md)
- Technical reviewers: [`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md)
- New contributors: [`docs/NEWCOMER_WORKFLOW.md`](docs/NEWCOMER_WORKFLOW.md)
- Evidence governance: [`docs/VALIDATION_GOVERNANCE.md`](docs/VALIDATION_GOVERNANCE.md)
- Public/private boundary: [`docs/IP_AND_DATA_BOUNDARY.md`](docs/IP_AND_DATA_BOUNDARY.md)

## The problem

Human genetic studies identify genomic regions associated with disease, but a
region can contain many correlated variants. Translating those associations into
a ranked, testable set of candidate variants remains slow, expensive, and prone
to false confidence when evaluation boundaries are weak.

Cembra AI is designed to turn fine-mapped genetic evidence and genomic context
into **auditable candidate rankings**. The system is built around a stricter
question than “can a model produce a high score?”:

> Does a pretrained genomic representation improve candidate ranking over an
> identically controlled model trained from random initialization, under a
> prospectively locked and leakage-resistant evaluation design?

## What is differentiated

1. **Complete-set supervision.** The pipeline preserves full fine-mapping
   membership and continuous evidence rather than collapsing a locus into a
   single positive and convenient negatives.
2. **Matched causal comparison.** Transfer and scratch arms share architecture,
   folds, training budget, candidate view, and downstream objective. Their
   initialization lineage is the controlled difference.
3. **Leakage-resistant topology.** Signals, physical variants, guarded loci, and
   known dependency groups are kept inside a single evaluation unit.
4. **Commit-before-measure governance.** Data views, folds, metrics, thresholds,
   code identity, and raw predictions are committed before result interpretation.
5. **Negative-result discipline.** A candidate that misses the locked practical
   effect requirement is stopped, even when secondary metrics look attractive.

![Cembra AI architecture](docs/images/architecture.svg)

## Validation status

The research infrastructure has completed end-to-end development evaluation,
including source preservation, reference-build harmonization, graph-governed
splits, target-blind representation learning, paired out-of-fold fitting, and
independent result reconstruction.

The public repository makes **no clinical, diagnostic, or deployment efficacy
claim**. External study-family-independent validation remains a required evidence
boundary before such claims can be considered. Exact internal results are
available only through controlled diligence under an appropriate confidentiality
agreement.

## Public repository contents

| Path | Purpose |
|---|---|
| `src/cembra_review/` | Representative, non-proprietary validation contracts and artifact utilities |
| `tests/` | CPU-only tests demonstrating deterministic and fail-closed behavior |
| `docs/` | Architecture, governance, reviewer workflow, and disclosure boundaries |
| `.github/workflows/` | Continuous integration, repository policy checks, and CodeQL |
| `VC_REVIEW.md` | Concise diligence guide and evidence map |

## Quick verification

```bash
git clone https://github.com/zibin-zhao/Cembra_AI.git
cd Cembra_AI
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest -q
```

The public test suite does not download genetic data, contact external services,
or require a GPU.

## Commercial and scientific boundary

Cembra AI is research software, not a medical device. Candidate rankings require
independent genetic replication and experimental follow-up. The public edition is
provided for evaluation only; no license to reuse the proprietary system is
granted. See [`LICENSE`](LICENSE) and
[`docs/IP_AND_DATA_BOUNDARY.md`](docs/IP_AND_DATA_BOUNDARY.md).

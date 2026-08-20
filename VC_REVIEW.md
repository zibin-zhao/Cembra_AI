# VC Technical Review Guide

This guide provides a disciplined route through the public Cembra AI diligence
edition. It is written for an investor, scientific adviser, or technical reviewer
who wants to distinguish a credible research platform from an attractive model
demo.

## Executive view

### Investment thesis

Genetic association discovery is scaling faster than biological interpretation.
Cembra AI addresses the interpretation bottleneck with an evidence-governed
ranking system that combines fine-mapping evidence, genomic sequence context,
and matched transfer-learning evaluation.

The core asset is not a single headline metric. It is an integrated system for:

- constructing continuous, locus-complete supervision from heterogeneous genetic
  evidence;
- preventing common leakage paths across correlated variants and studies;
- comparing pretrained and randomly initialized models under controlled parity;
- preserving a cryptographic audit trail from source data to final decision; and
- stopping weak candidates without retroactive metric or threshold changes.

### Why the approach can be defensible

The defensibility comes from the combination of data engineering, dependency
topology, evaluation governance, and accumulated negative-result knowledge.
Model architecture alone is replaceable; a reliable evidence system is harder to
rebuild.

### Current evidence boundary

The platform has demonstrated an end-to-end, independently reconstructable
development workflow. Public claims intentionally stop there. The next major
value inflection is validation on independently governed disease cohorts with
complete fine-mapping evidence and documented sample-overlap provenance.

## Suggested review paths

### Fifteen-minute review

1. Read the project thesis in [`README.md`](README.md).
2. Inspect the architecture diagram below.
3. Read “What is validated” and “What is not claimed” in this document.
4. Review the public/private boundary in
   [`docs/IP_AND_DATA_BOUNDARY.md`](docs/IP_AND_DATA_BOUNDARY.md).

### One-hour technical review

1. Read [`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md).
2. Read [`docs/VALIDATION_GOVERNANCE.md`](docs/VALIDATION_GOVERNANCE.md).
3. Run the public tests using
   [`docs/NEWCOMER_WORKFLOW.md`](docs/NEWCOMER_WORKFLOW.md).
4. Inspect the representative contracts in `src/cembra_review/`.
5. Review the diligence request list in
   [`docs/DILIGENCE_CHECKLIST.md`](docs/DILIGENCE_CHECKLIST.md).

## System map

![Cembra AI architecture](docs/images/architecture.svg)

The system separates five concerns:

1. **Source layer** — preserves source membership, continuous posterior evidence,
   genome build, and provenance.
2. **Governed dataset** — harmonizes variants and constructs dependency-aware
   components without using target values to choose the holdout.
3. **Representation layer** — learns or imports genomic representations without
   accessing sealed evaluation labels.
4. **Matched evaluation** — compares transfer and scratch under identical
   downstream conditions.
5. **Evidence ledger** — commits inputs, code identity, predictions, metrics, and
   go/no-go decisions in a replayable chain.

## What is validated

- Lossless source-membership ingestion and explicit missingness handling.
- Reference-build and allele validation with fail-closed harmonization.
- Structural locus grouping that prevents direct signal and variant sharing
  across supervised folds.
- Matched transfer-versus-scratch experiment contracts.
- Raw-prediction commitment before metric interpretation.
- Deterministic result reconstruction and artifact hash validation.
- Explicit documentation of unsuccessful candidates and protocol deviations.

## What is not claimed

- Clinical utility, diagnostic performance, or patient-level decision support.
- Study-family-independent generalization from the public development evidence.
- Prospective biological validation of prioritized candidates.
- A public benchmark result suitable for direct commercial comparison.

## Information available in controlled diligence

Subject to confidentiality and data-use restrictions, a diligence data room can
provide:

- exact data-source and cohort ledger;
- complete internal experiment register and preregistrations;
- exact model configurations and training budgets;
- immutable result manifests and independent reconstruction reports;
- detailed performance tables, confidence intervals, and failure analyses;
- selected source snapshots and executable provenance records where licensing
  permits; and
- roadmap assumptions, resource estimates, and partner-data requirements.

Raw third-party genetics data and any information restricted by source terms are
not redistributed.

## Questions a technical reviewer should ask

| Question | Public answer |
|---|---|
| How is leakage controlled? | By graph-governed evaluation units spanning signals, physical variants, guarded loci, and known dependency groups. |
| Is transfer compared fairly? | Yes. Public contracts require shared architecture, data, folds, budget, and objective, with initialization lineage as the intended difference. |
| Can metrics be changed after seeing results? | The governance design commits metric and decision policy before result interpretation. |
| Are negative experiments retained? | Yes. A no-go remains part of the evidence ledger and constrains subsequent work. |
| Does the current evidence prove clinical value? | No. Clinical and external-generalization claims are expressly excluded. |
| What unlocks the next value step? | Independently governed disease cohorts with complete posterior supervision and overlap provenance. |

## Reviewer contact

Open a GitHub issue for questions that can be discussed publicly. Confidential
diligence materials should be requested directly from the repository owner and
handled outside the public issue tracker.

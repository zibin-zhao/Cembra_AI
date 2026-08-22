# Public Research Boundary

## Why this repository is curated

The full Cembra Bio research environment contains proprietary implementation,
licensed genetics data, model weights, exact operational settings, and detailed
results. Publishing those materials would create avoidable intellectual-property,
licensing, and research-governance risk.

This repository is therefore a **public research interface**, not a source
distribution of the internal training system.

## Included publicly

- system architecture and evidence-governance design;
- representative validation contracts and deterministic artifact utilities;
- CPU-only tests demonstrating matched comparisons and fail-closed behavior;
- getting-started and evidence-review workflows; and
- security, contribution, and evaluation-only license policies.

## Excluded from the public repository

- exact model architecture, encoder identity, dimensions, context windows,
  training schedules, and decision thresholds;
- exact performance tables, confidence intervals, cohort counts, and private
  failure analyses;
- raw or derived genetics datasets restricted by source terms;
- participant-level or controlled-access information;
- checkpoints, weights, embeddings, predictions, and sealed evaluation content;
- internal source locations, infrastructure identifiers, credentials, and local
  filesystem paths; and
- presentations or informal work-in-progress materials.

## Controlled research access

Exact internal evidence can be reviewed in a controlled environment subject to an
appropriate confidentiality agreement and source-specific data restrictions.
Access should be least-privilege, time-bounded, logged, and revocable.

## Public claim policy

The public edition may describe validated system capabilities and evidence
boundaries. It must not publish a performance headline without the supporting
independent validation context, or imply clinical utility from development
evidence.

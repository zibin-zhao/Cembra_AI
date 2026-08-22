# Cembra Bio Architecture

## Design objective

Cembra Bio separates biological task definition, genomic representation,
downstream adaptation, evaluation topology, and evidence custody. The goal is
to make transfer behavior interpretable when either the biological task or the
genomic backbone changes.

![Cembra Bio reference architecture](images/architecture.svg)

The diagram shows the current variant-prioritization reference profile. Other
tasks can replace the source-evidence and task-head adapters while retaining the
same lineage, split, and artifact contracts.

## Adapter boundaries

### Task profile

A task profile identifies the phenotype, cohort, candidate universe, target
definition, allowed data sources, and claim boundary. Targets are not allowed
to influence the construction of held-out dependency components.

### Representation adapter

A representation adapter identifies the genomic context, backbone family,
revision, preprocessing, and initialization lineage. The same downstream task
can then compare pretrained, target-blind, and randomized representations
without hiding architecture drift.

### Prediction head

The head maps representations to a task objective. Its trainable
parameterization, optimizer budget, selection rule, and candidate view are part
of the comparison contract.

### Evaluation adapter

The evaluation adapter defines the primary metric, secondary guardrails,
uncertainty unit, fold topology, and decision rule. Correlated variants and
related studies are represented by governed components rather than independent
rows.

### Evidence ledger

The result is treated as an artifact graph:

```text
source receipts
  -> governed candidate view
  -> dependency-safe fold manifest
  -> model and initialization receipts
  -> per-fold predictions
  -> committed prediction bundle
  -> independent metric reconstruction
  -> advance or stop record
```

Each public artifact record binds a relative path, byte count, and SHA-256
digest. The internal system adds chronology, custody, environment, and replay
controls.

## Public code map

| Module | Contract demonstrated |
|---|---|
| `cembra_bio.contracts` | Matched transfer-versus-scratch comparison |
| `cembra_bio.artifacts` | Canonical artifact manifests and fail-closed verification |
| `cembra_bio.metrics` | Distribution validation, KL divergence, and component-equal aggregation |

The public package is deliberately small. It demonstrates stable research
contracts without exposing restricted data, model weights, operational
parameters, or internal performance.

## Reference application and limits

The current internal profile applies this architecture to osteoarthritis
variant prioritization. It demonstrates how one task fits the interface; it
does not establish universal performance. Independent task profiles and
external cohorts are required to test the broader research hypothesis.

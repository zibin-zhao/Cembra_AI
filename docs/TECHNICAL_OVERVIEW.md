# Technical Overview

## Design objective

Cembra AI ranks candidate disease-associated variants while preserving the
structure and uncertainty of fine-mapping evidence. The architecture is designed
to make the comparison between pretrained and randomly initialized genomic
representations scientifically interpretable.

![Cembra AI architecture](images/architecture.svg)

## Data plane

### Source preservation

Source releases are ingested as complete membership sets with posterior evidence,
alleles, genome build, source identifiers, and provenance. Missing values remain
missing; unreported variants are not silently converted into negative labels.

### Harmonization

Variants are normalized against a pinned reference genome. Coordinate mapping,
allele orientation, indel representation, and reference compatibility are
validated explicitly. Ambiguous or inconsistent records fail closed and remain
visible in the audit ledger.

### Governed topology

Evaluation units are graph components rather than independent rows. Structural
edges can represent shared signals, physical variants, guarded locus overlap,
study identity, publication identity, and known cohort dependence. Target values
are excluded from split selection.

## Model plane

### Representation

The private system supports pretrained genomic encoders and target-blind auxiliary
representation learning. Public documentation intentionally omits exact encoder
identity, dimensions, context size, weights, and optimization parameters.

### Matched comparison

Every transfer model is paired with a scratch model under a shared contract:

- identical architecture and trainable parameterization;
- identical candidate view and folds;
- identical downstream objective and optimizer budget;
- identical result reporting; and
- separately committed initialization lineage.

The representative implementation in `src/cembra_review/contracts.py` exposes
this public invariant.

## Evidence plane

The pipeline treats result production as an artifact graph:

```text
source receipts
  -> governed candidate view
  -> fold and exclusion manifests
  -> initialization receipts
  -> per-fold checkpoints and predictions
  -> committed raw prediction bundle
  -> metric reconstruction
  -> decision receipt
```

Each public artifact utility records relative path, size, and SHA-256 digest. The
private system adds stronger chronology, custody, and replay controls.

## Evaluation principles

- Distributional targets preserve within-set evidence.
- Signals are aggregated equally within graph components.
- Components, rather than raw rows, define the principal uncertainty unit.
- Secondary classification metrics cannot override the locked primary decision.
- Result interpretation begins only after raw predictions have been committed.

## Security and privacy

The model operates on research genetics data whose licensing and participant
privacy constraints vary by source. Raw data and restricted derived artifacts are
kept outside this public repository. The public code contains no credentials,
checkpoints, participant information, or operational data locations.

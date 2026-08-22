# Cembra Bio Platform Overview

## Research thesis

Genetic association studies identify disease-linked regions, but turning those
regions into ranked, testable biological hypotheses remains difficult. The
bottleneck is not only model capacity. It is the combination of uncertain
supervision, correlated candidates, data provenance, fair transfer baselines,
and evidence that can be reconstructed after a result is reported.

Cembra Bio is a research framework for **universal genomic transfer models**:
models and evaluation contracts that can be adapted across biological tasks
without changing the scientific rules of comparison.

## Scope of “universal”

Universal is an interface goal, not a completed validation claim. The framework
is designed to support multiple:

- phenotypes and study families;
- genomic context representations;
- pretrained and target-blind backbones;
- ranking and distributional objectives; and
- dependency-aware evaluation units.

The current reference application prioritizes osteoarthritis-associated
variants. Cross-disease and prospective biological validation remain future
evidence milestones.

## System layers

![Cembra Bio architecture](docs/images/architecture.svg)

1. **Source evidence** preserves complete membership, uncertainty, genome build,
   and provenance.
2. **Governed data** harmonizes candidates and constructs dependency-safe
   evaluation components without using target values to choose the holdout.
3. **Representation adapters** make pretrained, target-blind, and randomized
   genomic representations comparable through explicit lineage receipts.
4. **Task heads** adapt representations to a biological objective under a
   matched budget.
5. **Evidence reconstruction** commits predictions and rebuilds metrics before
   an advance or stop decision is interpreted.

## Why matched comparison matters

A pretrained model should not receive credit for differences in architecture,
candidate view, folds, downstream objective, or optimizer budget. Cembra Bio's
public `ExperimentContract` makes those shared fields explicit and permits the
initialization lineage to differ.

The framework also distinguishes fixed, label-free score combinations from
learned ensembles. A learned stack requires nested out-of-fold predictions;
fitting a meta-model on complete global out-of-fold scores and evaluating it on
those same rows is not treated as independent evidence.

## Current evidence boundary

The research infrastructure has completed development-stage workflows covering
source preservation, reference harmonization, graph-governed splits,
target-blind representation learning, paired out-of-fold fitting, immutable
artifacts, and independent metric reconstruction.

This repository does not claim:

- clinical utility or patient-level decision support;
- a released foundation-model checkpoint;
- cross-disease or study-family-independent generalization;
- prospective biological validation; or
- public performance suitable for direct product comparison.

## Public implementation

The `cembra_bio` package contains public, non-sensitive examples of:

- matched transfer-versus-scratch contracts;
- deterministic artifact manifests and mutation detection;
- probability-distribution validation and KL divergence; and
- component-equal aggregation.

The private research system contains additional data connectors, model
implementations, compute controls, training artifacts, and protected evidence.
See [`docs/PUBLIC_RESEARCH_BOUNDARY.md`](docs/PUBLIC_RESEARCH_BOUNDARY.md).

## Roadmap

1. Formalize task and representation adapter interfaces.
2. Add independently governed phenotype profiles.
3. Compare multiple genomic foundation-model families under one nested
   evaluation contract.
4. Validate transfer behavior across study families and cohorts.
5. Connect statistically supported candidates to experimental follow-up.

## Review paths

For a quick orientation, read this document and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). For a hands-on check, follow
[`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md), run the public tests, and
inspect the contracts in `src/cembra_bio/`.

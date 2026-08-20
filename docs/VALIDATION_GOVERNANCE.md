# Validation Governance

## Purpose

Complex biological models can look strong for the wrong reasons: correlated
variants cross a split, the same study appears in train and test, the preferred
metric is selected after results are visible, or an attractive secondary number
is mistaken for biological ranking quality. Cembra AI treats these as system
risks rather than analyst judgment calls.

![Evidence governance loop](images/governance.svg)

## Commit-before-measure contract

Before model scores are inspected, the internal protocol fixes:

- source and dataset identity;
- candidate inclusion policy;
- dependency topology and folds;
- model-role identity and initialization lineage;
- training budget and selection rule;
- primary metric, uncertainty procedure, and practical-effect requirement; and
- permitted guardrails and claim language.

## Fail-closed controls

The workflow stops when an artifact is missing, mutated, ambiguous, inconsistent
with its declared role, or produced outside its authorized chronology. Recovery
from interruption uses validated immutable generations rather than silently
restarting or accepting partial state.

## Independent reconstruction

An independent audit reopens committed predictions, reconstructs held-out
coverage, recalculates the selected metric, and compares the result with the
producer's receipt. Scientific claims are based on reconstructable artifacts,
not screenshots or copied scalar summaries.

## Claim hierarchy

1. **Engineering validation** — the pipeline executes deterministically and its
   artifacts verify.
2. **Development evidence** — the candidate is evaluated on held-out structural
   components from the available development sources.
3. **External generalization** — entire independent study-family blocks are absent
   from development.
4. **Biological validation** — prioritized candidates are tested in an appropriate
   experimental system.
5. **Clinical validation** — the system demonstrates utility for a defined
   clinical use under an appropriate regulatory framework.

The current public edition supports discussion of the first two levels only. It
does not collapse them into an external, biological, or clinical claim.

## Negative results

A candidate that misses the preregistered decision criterion is recorded as a
no-go. The threshold is not weakened, the objective is not swapped, and the
candidate is not promoted on a more flattering secondary metric. This preserves
research capital by preventing repeated exploration of a closed branch.

"""Representative matched-comparison contracts.

These contracts expose the evaluation philosophy without publishing proprietary
model structure, hyperparameters, thresholds, or result values.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ModelArm(str, Enum):
    TRANSFER = "transfer_pretrained"
    SCRATCH = "scratch_randomized"


@dataclass(frozen=True)
class ExperimentContract:
    arm: ModelArm
    architecture_id: str
    candidate_view_id: str
    fold_manifest_id: str
    objective_id: str
    optimizer_budget_id: str
    initialization_lineage_id: str


def validate_matched_comparison(
    transfer: ExperimentContract,
    scratch: ExperimentContract,
) -> None:
    if transfer.arm is not ModelArm.TRANSFER:
        raise ValueError("transfer contract has the wrong role")
    if scratch.arm is not ModelArm.SCRATCH:
        raise ValueError("scratch contract has the wrong role")

    shared_fields = (
        "architecture_id",
        "candidate_view_id",
        "fold_manifest_id",
        "objective_id",
        "optimizer_budget_id",
    )
    mismatches = [
        field
        for field in shared_fields
        if getattr(transfer, field) != getattr(scratch, field)
    ]
    if mismatches:
        raise ValueError(f"comparison is not matched: {', '.join(mismatches)}")
    if transfer.initialization_lineage_id == scratch.initialization_lineage_id:
        raise ValueError("transfer and scratch must have distinct initialization lineages")

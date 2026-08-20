import pytest

from cembra_review.contracts import ExperimentContract, ModelArm, validate_matched_comparison


def contract(arm: ModelArm, *, architecture: str = "shared", lineage: str = "lineage"):
    return ExperimentContract(
        arm=arm,
        architecture_id=architecture,
        candidate_view_id="candidate-view",
        fold_manifest_id="folds",
        objective_id="objective",
        optimizer_budget_id="budget",
        initialization_lineage_id=lineage,
    )


def test_matched_comparison_accepts_only_initialization_difference():
    validate_matched_comparison(
        contract(ModelArm.TRANSFER, lineage="pretrained"),
        contract(ModelArm.SCRATCH, lineage="randomized"),
    )


def test_matched_comparison_rejects_architecture_drift():
    with pytest.raises(ValueError, match="architecture_id"):
        validate_matched_comparison(
            contract(ModelArm.TRANSFER, architecture="transfer-arch", lineage="pretrained"),
            contract(ModelArm.SCRATCH, architecture="scratch-arch", lineage="randomized"),
        )


def test_matched_comparison_rejects_shared_initialization_lineage():
    with pytest.raises(ValueError, match="distinct"):
        validate_matched_comparison(
            contract(ModelArm.TRANSFER, lineage="same"),
            contract(ModelArm.SCRATCH, lineage="same"),
        )

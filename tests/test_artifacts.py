import copy

import pytest

from cembra_review.artifacts import build_manifest, validate_manifest


def test_manifest_round_trip_and_mutation_detection(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("alpha\n", encoding="utf-8")
    second.write_text("beta\n", encoding="utf-8")

    manifest = build_manifest(tmp_path, [second, first])
    assert [item["path"] for item in manifest["artifacts"]] == ["first.txt", "second.txt"]
    validate_manifest(tmp_path, manifest)

    first.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        validate_manifest(tmp_path, manifest)


def test_manifest_rejects_escape_and_duplicate(tmp_path):
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("content\n", encoding="utf-8")
    manifest = build_manifest(tmp_path, [artifact])

    escaped = copy.deepcopy(manifest)
    escaped["artifacts"][0]["path"] = "../artifact.txt"
    with pytest.raises(ValueError, match="escapes"):
        validate_manifest(tmp_path, escaped)

    duplicated = copy.deepcopy(manifest)
    duplicated["artifacts"].append(copy.deepcopy(duplicated["artifacts"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        validate_manifest(tmp_path, duplicated)

"""Small artifact-ledger utilities used by the public research examples.

The production system contains additional custody, chronology, and provenance
controls. This module demonstrates the public contract: every file is identified
by a relative path, byte count, and SHA-256 digest; validation fails closed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactRecord:
    path: str
    size_bytes: int
    sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record_artifact(root: Path, path: Path) -> ArtifactRecord:
    root = root.resolve()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("artifact must remain inside the declared root") from exc
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return ArtifactRecord(
        path=relative.as_posix(),
        size_bytes=resolved.stat().st_size,
        sha256=sha256_file(resolved),
    )


def build_manifest(root: Path, paths: Iterable[Path]) -> dict[str, object]:
    records = sorted((record_artifact(root, path) for path in paths), key=lambda item: item.path)
    if len({item.path for item in records}) != len(records):
        raise ValueError("manifest contains duplicate artifact paths")
    return {
        "schema": "cembra-public-artifact-manifest.v1",
        "artifacts": [asdict(item) for item in records],
    }


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_manifest(root: Path, manifest: dict[str, object]) -> None:
    if set(manifest) != {"schema", "artifacts"}:
        raise ValueError("manifest key set is not canonical")
    if manifest["schema"] != "cembra-public-artifact-manifest.v1":
        raise ValueError("unsupported manifest schema")
    artifacts = manifest["artifacts"]
    if not isinstance(artifacts, list):
        raise TypeError("artifacts must be a list")

    seen: set[str] = set()
    for raw in artifacts:
        if not isinstance(raw, dict) or set(raw) != {"path", "size_bytes", "sha256"}:
            raise ValueError("artifact record is not canonical")
        relative = Path(str(raw["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("artifact path escapes the declared root")
        if relative.as_posix() in seen:
            raise ValueError("duplicate artifact path")
        seen.add(relative.as_posix())

        resolved = (root / relative).resolve()
        try:
            resolved.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError("artifact path escapes the declared root") from exc
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        if resolved.stat().st_size != raw["size_bytes"]:
            raise ValueError(f"artifact size mismatch: {relative.as_posix()}")
        if sha256_file(resolved) != raw["sha256"]:
            raise ValueError(f"artifact digest mismatch: {relative.as_posix()}")

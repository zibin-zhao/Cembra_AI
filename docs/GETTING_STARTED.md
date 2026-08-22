# Getting Started with Cembra Bio

This guide verifies the public Cembra Bio contracts without genetics data, a
GPU, or access to the internal research environment.

## 1. Understand the boundary

Read these documents in order:

1. [`../README.md`](../README.md)
2. [`../PLATFORM_OVERVIEW.md`](../PLATFORM_OVERVIEW.md)
3. [`ARCHITECTURE.md`](ARCHITECTURE.md)
4. [`EVIDENCE_GOVERNANCE.md`](EVIDENCE_GOVERNANCE.md)
5. [`PUBLIC_RESEARCH_BOUNDARY.md`](PUBLIC_RESEARCH_BOUNDARY.md)

The public package demonstrates research and validation contracts. It is not a
model checkpoint, clinical tool, or source distribution of the internal
training system.

## 2. Create an environment

```bash
git clone https://github.com/zibin-zhao/cembra-bio.git
cd cembra-bio
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and verify:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

## 3. Read the public code

| File | Question it answers |
|---|---|
| `src/cembra_bio/contracts.py` | Which fields must remain matched when comparing transfer with scratch? |
| `src/cembra_bio/artifacts.py` | Does an artifact mutation fail validation instead of silently changing the record? |
| `src/cembra_bio/metrics.py` | Are probability distributions and dependency components handled explicitly? |

## 4. Run focused tests

```bash
pytest tests/test_contracts.py -q
pytest tests/test_artifacts.py -q
pytest tests/test_metrics.py -q
```

The artifact test deliberately mutates a fixture after its manifest is built
and confirms that validation fails.

## 5. Understand the universal interface

When evaluating a new task or backbone, define:

- task and cohort identity;
- candidate view and dependency topology;
- representation family and initialization lineage;
- objective and optimizer budget;
- out-of-fold prediction protocol;
- primary metric and uncertainty unit; and
- the claim that the resulting evidence is allowed to support.

Changing one of these after inspecting outcomes creates a new experiment, not a
continuation of the old one.

## 6. Review repository controls

- `.github/workflows/ci.yml` runs tests, lint, and public repository checks.
- `.github/workflows/codeql.yml` performs static security analysis.
- `.github/CODEOWNERS` identifies the repository owner.
- `SECURITY.md` defines the disclosure policy.

Use [`EVIDENCE_REVIEW_CHECKLIST.md`](EVIDENCE_REVIEW_CHECKLIST.md) when
reviewing a new research claim.

# Newcomer Workflow

This guide lets a new reviewer verify the public repository without genetics
data, GPU access, or knowledge of the private implementation.

## 1. Understand the boundary

Read these documents in order:

1. [`../README.md`](../README.md)
2. [`../VC_REVIEW.md`](../VC_REVIEW.md)
3. [`TECHNICAL_OVERVIEW.md`](TECHNICAL_OVERVIEW.md)
4. [`VALIDATION_GOVERNANCE.md`](VALIDATION_GOVERNANCE.md)
5. [`IP_AND_DATA_BOUNDARY.md`](IP_AND_DATA_BOUNDARY.md)

The public package demonstrates validation design. It is not the production
model and does not include private metrics or datasets.

## 2. Create an environment

```bash
git clone https://github.com/zibin-zhao/Cembra_AI.git
cd Cembra_AI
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

Install and test:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest -q
ruff check .
```

## 3. Read the representative code

| File | Review question |
|---|---|
| `src/cembra_review/contracts.py` | Are transfer and scratch roles forced to share the correct experimental fields? |
| `src/cembra_review/artifacts.py` | Do artifact changes fail validation instead of being silently accepted? |
| `src/cembra_review/metrics.py` | Are distributions and component-equal aggregation handled explicitly? |

## 4. Run focused checks

```bash
pytest tests/test_contracts.py -q
pytest tests/test_artifacts.py -q
pytest tests/test_metrics.py -q
```

Then deliberately change a test fixture or artifact after its manifest is built.
Validation should fail rather than update the expected value automatically.

## 5. Review the GitHub controls

- `.github/workflows/ci.yml` runs tests, lint, and repository policy checks.
- `.github/workflows/codeql.yml` performs static security analysis.
- `.github/CODEOWNERS` identifies the public repository owner.
- `SECURITY.md` defines the disclosure policy.

## 6. Ask the right diligence questions

Use [`DILIGENCE_CHECKLIST.md`](DILIGENCE_CHECKLIST.md) to request private evidence.
Do not ask for restricted third-party data to be attached to a public issue.

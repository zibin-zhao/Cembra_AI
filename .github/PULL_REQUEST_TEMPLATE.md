## Summary

Describe the public-safe change and why it improves technical review.

## Validation

- [ ] `pytest -q`
- [ ] `ruff check .`
- [ ] No credentials, protected data, model weights, raw predictions, or local paths
- [ ] No presentations or confidential diligence artifacts
- [ ] Public claims remain within the documented evidence boundary

## Disclosure review

Explain whether this change reveals any model parameter, result, dataset scale,
decision threshold, or proprietary implementation detail.

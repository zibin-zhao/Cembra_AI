"""Public examples of distributional and component-equal evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def normalize_distribution(values: Sequence[float]) -> tuple[float, ...]:
    if not values:
        raise ValueError("distribution cannot be empty")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("distribution values must be finite and non-negative")
    total = math.fsum(values)
    if total <= 0:
        raise ValueError("distribution mass must be positive")
    return tuple(value / total for value in values)


def kl_divergence(target: Sequence[float], prediction: Sequence[float]) -> float:
    if len(target) != len(prediction):
        raise ValueError("target and prediction lengths differ")
    q = normalize_distribution(target)
    p = normalize_distribution(prediction)
    if any(probability <= 0 for probability in p):
        raise ValueError("prediction must assign positive mass to every candidate")
    return math.fsum(q_i * math.log(q_i / p_i) for q_i, p_i in zip(q, p, strict=True) if q_i > 0)


def component_equal_mean(component_values: Mapping[str, Iterable[float]]) -> float:
    if not component_values:
        raise ValueError("at least one component is required")
    component_means: list[float] = []
    for component_id in sorted(component_values):
        values = tuple(component_values[component_id])
        if not values or any(not math.isfinite(value) for value in values):
            raise ValueError(f"invalid values for component {component_id}")
        component_means.append(math.fsum(values) / len(values))
    return math.fsum(component_means) / len(component_means)

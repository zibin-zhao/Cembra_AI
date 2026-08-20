import math

import pytest

from cembra_review.metrics import component_equal_mean, kl_divergence, normalize_distribution


def test_normalization_and_kl_identity():
    normalized = normalize_distribution([2.0, 3.0, 5.0])
    assert math.isclose(math.fsum(normalized), 1.0)
    assert math.isclose(kl_divergence(normalized, normalized), 0.0, abs_tol=1e-14)


def test_component_equal_mean_does_not_weight_large_components_more():
    value = component_equal_mean({"large": [0.0] * 10, "small": [1.0]})
    assert value == 0.5


@pytest.mark.parametrize("values", [[], [0.0, 0.0], [1.0, -1.0], [float("nan"), 1.0]])
def test_invalid_distributions_fail_closed(values):
    with pytest.raises(ValueError):
        normalize_distribution(values)

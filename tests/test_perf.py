"""Offline tests for the shared performance helpers."""

from __future__ import annotations

import pytest

from weightless.perf import percentile


def test_percentile_endpoints_and_interpolation():
    assert percentile([], 0.95) == 0.0
    assert percentile([1, 2, 3], 0.0) == 1.0
    assert percentile([1, 2, 3], 1.0) == 3.0
    assert percentile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)


@pytest.mark.parametrize("bad", [-0.5, 1.5, float("nan")])
def test_percentile_rejects_quantiles_outside_0_to_1(bad):
    with pytest.raises(ValueError):
        percentile([1, 2, 3], bad)

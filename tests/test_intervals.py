"""Tests for t-based confidence-interval estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from equity_statistics.intervals import (
    quarterly_aggregate,
    quarterly_confidence_intervals,
    t_confidence_interval,
)


def test_ci_matches_manual_formula():
    """The interval half-width equals t_{alpha/2, n-1} * s / sqrt(n)."""
    sample = np.array([0.01, -0.02, 0.015, 0.0, 0.03, -0.01, 0.02])
    ci = t_confidence_interval(sample, confidence=0.95)

    n = sample.size
    mean = sample.mean()
    s = sample.std(ddof=1)
    se = s / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, n - 1)

    assert ci.n == n
    assert ci.df == n - 1
    assert ci.mean == pytest.approx(mean)
    assert ci.standard_error == pytest.approx(se)
    assert ci.t_critical == pytest.approx(t_crit)
    assert ci.lower == pytest.approx(mean - t_crit * se)
    assert ci.upper == pytest.approx(mean + t_crit * se)


def test_ci_matches_scipy_interval():
    """Bounds agree with scipy.stats.t.interval on the same sample."""
    rng = np.random.default_rng(0)
    sample = rng.normal(0.001, 0.02, size=200)
    ci = t_confidence_interval(sample, confidence=0.95)

    lo, hi = stats.t.interval(
        0.95,
        df=sample.size - 1,
        loc=sample.mean(),
        scale=sample.std(ddof=1) / np.sqrt(sample.size),
    )
    assert ci.lower == pytest.approx(lo)
    assert ci.upper == pytest.approx(hi)


def test_higher_confidence_is_wider():
    """A 99% interval is strictly wider than a 90% interval."""
    rng = np.random.default_rng(1)
    sample = rng.normal(0.0, 0.01, size=120)
    w90 = t_confidence_interval(sample, 0.90)
    w99 = t_confidence_interval(sample, 0.99)
    width90 = w90.upper - w90.lower
    width99 = w99.upper - w99.lower
    assert width99 > width90


def test_invalid_confidence_and_tiny_sample():
    """Out-of-range confidence and n<2 raise ValueError."""
    with pytest.raises(ValueError):
        t_confidence_interval(np.array([0.1, 0.2]), confidence=1.5)
    with pytest.raises(ValueError):
        t_confidence_interval(np.array([0.1]), confidence=0.95)


def test_nan_values_dropped():
    """NaN observations are excluded from n and the estimate."""
    sample = np.array([0.01, np.nan, 0.02, 0.03])
    ci = t_confidence_interval(sample, 0.95)
    assert ci.n == 3
    assert ci.mean == pytest.approx(np.array([0.01, 0.02, 0.03]).mean())


def _daily_index(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2021-01-01", periods=n)


def test_quarterly_aggregate_counts_and_moments():
    """Quarterly aggregation reports per-quarter mean, variance, and count."""
    idx = _daily_index(180)
    rng = np.random.default_rng(2)
    series = pd.Series(rng.normal(0.0005, 0.01, size=180), index=idx)
    agg = quarterly_aggregate(series)

    # Recompute the first quarter by hand.
    first_q = series.index.to_period("Q")[0]
    mask = series.index.to_period("Q") == first_q
    assert agg.loc[first_q, "n"] == int(mask.sum())
    assert agg.loc[first_q, "mean"] == pytest.approx(series[mask].mean())
    assert agg.loc[first_q, "var"] == pytest.approx(series[mask].var(ddof=1))


def test_quarterly_confidence_intervals_shape_and_df():
    """Per-quarter CIs carry the right df (n-1) and finite bounds."""
    idx = _daily_index(252)
    rng = np.random.default_rng(3)
    series = pd.Series(rng.normal(0.0, 0.01, size=252), index=idx)
    qci = quarterly_confidence_intervals(series, confidence=0.95)
    assert not qci.empty
    assert (qci["df"] == qci["n"] - 1).all()
    assert (qci["lower"] < qci["mean"]).all()
    assert (qci["mean"] < qci["upper"]).all()

"""Tests for CAPM beta estimation on returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from equity_statistics.capm import beta, rolling_beta


def _market(n: int = 400, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(rng.normal(0.0004, 0.011, size=n), index=idx)


def test_market_beta_against_itself_is_one():
    """Beta of the market regressed on itself is exactly 1."""
    m = _market()
    est = beta(m, m, confidence=0.95)
    assert est.beta == pytest.approx(1.0, abs=1e-9)
    assert est.r_squared == pytest.approx(1.0, abs=1e-9)


def test_leveraged_series_beta_is_two():
    """A 2x-leveraged copy of the market (plus alpha) has beta == 2."""
    m = _market(seed=4)
    stock = 0.0002 + 2.0 * m  # deterministic 2x exposure, no idiosyncratic noise
    est = beta(stock, m, confidence=0.95)
    assert est.beta == pytest.approx(2.0, abs=1e-9)
    assert est.alpha == pytest.approx(0.0002, abs=1e-9)
    # With a perfect linear relation, R^2 is 1.
    assert est.r_squared == pytest.approx(1.0, abs=1e-9)


def test_beta_equals_covariance_ratio_and_ols_slope():
    """Beta matches both Cov/Var and the scipy OLS slope on noisy data."""
    m = _market(seed=5)
    rng = np.random.default_rng(6)
    stock = 0.0001 + 1.3 * m + pd.Series(
        rng.normal(0.0, 0.008, size=len(m)), index=m.index
    )
    est = beta(stock, m, confidence=0.95)

    cov = np.cov(stock.to_numpy(), m.to_numpy(), ddof=1)
    cov_ratio = cov[0, 1] / cov[1, 1]
    lin = stats.linregress(m.to_numpy(), stock.to_numpy())

    assert est.beta == pytest.approx(cov_ratio)
    assert est.beta == pytest.approx(lin.slope)
    # scipy's slope stderr should match our OLS slope SE.
    assert est.standard_error == pytest.approx(lin.stderr, rel=1e-6)


def test_beta_confidence_interval_brackets_and_widens():
    """The CI brackets the point estimate and 99% is wider than 90%."""
    m = _market(seed=7)
    rng = np.random.default_rng(8)
    stock = 1.1 * m + pd.Series(rng.normal(0.0, 0.01, size=len(m)), index=m.index)
    c90 = beta(stock, m, confidence=0.90)
    c99 = beta(stock, m, confidence=0.99)
    assert c90.lower < c90.beta < c90.upper
    assert (c99.upper - c99.lower) > (c90.upper - c90.lower)


def test_interpretation_labels():
    """Aggressive / defensive / market-neutral labels follow the beta sign."""
    m = _market(seed=9)
    aggressive = beta(1.5 * m, m).interpretation()
    defensive = beta(0.5 * m, m).interpretation()
    neutral = beta(m, m).interpretation()
    assert aggressive == "aggressive"
    assert defensive == "defensive"
    assert neutral == "market-neutral"


def test_rolling_beta_recovers_known_slope():
    """Rolling beta of a noiseless 1.5x series is ~1.5 across windows."""
    m = _market(n=300, seed=10)
    stock = 1.5 * m
    rb = rolling_beta(stock, m, window=60)
    valid = rb["beta"].dropna()
    assert len(valid) > 0
    assert np.allclose(valid.to_numpy(), 1.5, atol=1e-9)


def test_beta_requires_overlap():
    """Insufficient overlapping observations raise ValueError."""
    a = pd.Series([0.01, 0.02], index=pd.bdate_range("2020-01-01", periods=2))
    b = pd.Series([0.01, 0.02], index=pd.bdate_range("2020-01-01", periods=2))
    with pytest.raises(ValueError):
        beta(a, b)


def test_beta_zero_market_variance_raises():
    """A constant market series makes beta undefined and raises ValueError."""
    idx = pd.bdate_range("2020-01-01", periods=20)
    m = pd.Series([0.001] * 20, index=idx)  # no variation
    rng = np.random.default_rng(11)
    s = pd.Series(rng.normal(0.0, 0.01, size=20), index=idx)
    with pytest.raises(ValueError):
        beta(s, m)


def test_rolling_beta_uses_matched_sample_with_gaps():
    """With a gap and min_periods<window, beta uses the complete-pair sample.

    Reproduces the case where rolling covariance (pairwise complete) and the
    market variance must be computed on the same observations.
    """
    idx = pd.bdate_range("2020-01-01", periods=3)
    market = pd.Series([1.0, 2.0, 3.0], index=idx)
    stock = pd.Series([2.0, np.nan, 6.0], index=idx)  # gap on day 2
    rb = rolling_beta(stock, market, window=3, min_periods=2)
    last = rb["beta"].iloc[-1]
    # Complete pairs are (s=2,m=1) and (s=6,m=3): Cov([2,6],[1,3]) / Var([1,3])
    # = 4 / 2 = 2. The buggy version would use Var([1,2,3]) = 1 -> beta 4.
    assert last == pytest.approx(2.0)

"""Tests for Sharpe ratios and the Markowitz efficient frontier."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from equity_statistics.metrics import TRADING_DAYS
from equity_statistics.portfolio import (
    efficient_frontier,
    max_sharpe_portfolio,
    min_variance_portfolio,
    sharpe_ratio,
)


def test_sharpe_on_known_series():
    """Sharpe equals annualized excess mean over annualized volatility."""
    rng = np.random.default_rng(0)
    daily = pd.Series(rng.normal(0.0008, 0.012, size=600))
    rf = 0.03
    sr = sharpe_ratio(daily, risk_free_rate=rf)

    ann_mean = daily.mean() * TRADING_DAYS
    ann_vol = daily.std(ddof=1) * np.sqrt(TRADING_DAYS)
    expected = (ann_mean - rf) / ann_vol
    assert sr == pytest.approx(expected)


def test_sharpe_zero_volatility_is_nan():
    """A constant series has zero volatility and an undefined Sharpe."""
    flat = pd.Series([0.001] * 50)
    assert np.isnan(sharpe_ratio(flat))


@pytest.fixture
def toy_inputs() -> tuple[pd.Series, pd.DataFrame]:
    """Build a small annualized (mu, Sigma) pair with three assets."""
    assets = ["A", "B", "C"]
    mu = pd.Series([0.08, 0.12, 0.15], index=assets)
    # Positive-definite covariance with mild correlations.
    sigma = pd.DataFrame(
        [
            [0.0400, 0.0060, 0.0030],
            [0.0060, 0.0900, 0.0120],
            [0.0030, 0.0120, 0.1600],
        ],
        index=assets,
        columns=assets,
    )
    return mu, sigma


def test_min_variance_weights_valid(toy_inputs):
    """Long-only min-variance weights are non-negative and sum to one."""
    mu, sigma = toy_inputs
    p = min_variance_portfolio(mu, sigma, long_only=True)
    assert p.weights.sum() == pytest.approx(1.0)
    assert (p.weights >= -1e-9).all()


def test_min_variance_is_lowest_variance(toy_inputs):
    """No long-only portfolio beats the min-variance portfolio's variance."""
    mu, sigma = toy_inputs
    p = min_variance_portfolio(mu, sigma, long_only=True)
    rng = np.random.default_rng(1)
    sig = sigma.to_numpy()
    for _ in range(2000):
        w = rng.dirichlet(np.ones(3))
        var = float(w @ sig @ w)
        assert var >= p.volatility**2 - 1e-8


def test_closed_form_min_variance_matches_formula(toy_inputs):
    """Unconstrained min-variance equals Sigma^{-1} 1 / (1' Sigma^{-1} 1)."""
    mu, sigma = toy_inputs
    p = min_variance_portfolio(mu, sigma, long_only=False)
    inv = np.linalg.inv(sigma.to_numpy())
    ones = np.ones(3)
    w_expected = inv @ ones / (ones @ inv @ ones)
    assert np.allclose(p.weights.to_numpy(), w_expected)


def test_max_sharpe_sane(toy_inputs):
    """Max-Sharpe is long-only valid and has the highest Sharpe of the three."""
    mu, sigma = toy_inputs
    rf = 0.02
    msr = max_sharpe_portfolio(mu, sigma, risk_free_rate=rf, long_only=True)
    mvp = min_variance_portfolio(mu, sigma, risk_free_rate=rf, long_only=True)
    assert msr.weights.sum() == pytest.approx(1.0)
    assert (msr.weights >= -1e-9).all()
    # The tangency portfolio's Sharpe should be at least the min-variance one.
    assert msr.sharpe >= mvp.sharpe - 1e-6

    # Beat a sample of random long-only portfolios.
    rng = np.random.default_rng(2)
    mu_a, sig_a = mu.to_numpy(), sigma.to_numpy()
    for _ in range(2000):
        w = rng.dirichlet(np.ones(3))
        ret = float(w @ mu_a)
        vol = float(np.sqrt(w @ sig_a @ w))
        assert (ret - rf) / vol <= msr.sharpe + 1e-6


def test_tangency_no_excess_return_raises():
    """When every asset's excess return is zero, the tangency is undefined."""
    assets = ["A", "B"]
    rf = 0.02
    mu = pd.Series([rf, rf], index=assets)  # zero excess for both
    sigma = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]], index=assets, columns=assets
    )
    with pytest.raises(ValueError):
        max_sharpe_portfolio(mu, sigma, risk_free_rate=rf, long_only=False)


def test_tangency_negative_normalizer_raises():
    """A risk-free rate above the min-variance return has no tangency maximum."""
    assets = ["A", "B"]
    mu = pd.Series([0.01, 0.02], index=assets)
    sigma = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]], index=assets, columns=assets
    )
    with pytest.raises(ValueError):
        max_sharpe_portfolio(mu, sigma, risk_free_rate=0.04, long_only=False)


def test_efficient_frontier_monotone_and_spans(toy_inputs):
    """The frontier spans [min mu, max mu] and volatility rises with return."""
    mu, sigma = toy_inputs
    ef = efficient_frontier(mu, sigma, n_points=40, long_only=True)
    assert not ef.empty
    assert ef["target_return"].min() == pytest.approx(float(mu.min()))
    assert ef["target_return"].max() == pytest.approx(float(mu.max()))
    # Sort by target return; on the upper frontier, vol is non-decreasing past
    # the global minimum-variance point. Check the top half is monotone up.
    by_ret = ef.sort_values("target_return").reset_index(drop=True)
    mvp_return = by_ret.loc[by_ret["volatility"].idxmin(), "target_return"]
    upper = by_ret[by_ret["target_return"] >= mvp_return]
    vols = upper["volatility"].to_numpy()
    assert np.all(np.diff(vols) >= -1e-6)

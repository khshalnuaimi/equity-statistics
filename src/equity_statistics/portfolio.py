"""Portfolio analysis: Sharpe ratios and the Markowitz efficient frontier.

Mean-variance portfolio theory (Markowitz, 1952) chooses asset weights ``w`` to
trade off expected return ``w' mu`` against variance ``w' Sigma w``. Two special
portfolios anchor the analysis:

* the **global minimum-variance** portfolio, which minimizes ``w' Sigma w``
  subject to ``sum(w) = 1``; and
* the **maximum-Sharpe (tangency)** portfolio, which maximizes the Sharpe ratio
  ``(w' mu - r_f) / sqrt(w' Sigma w)``.

Both have closed forms when short selling is allowed. We also expose a
long-only variant solved with :func:`scipy.optimize.minimize` (weights
constrained to be non-negative and sum to one), and we trace the efficient
frontier by sweeping target returns. Inputs are **annualized** expected returns
and covariance throughout, so the risk-free rate and Sharpe ratios are on an
annual basis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import optimize

from .metrics import TRADING_DAYS, annualize_return, annualize_volatility


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    *,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualized Sharpe ratio of a single return series.

    Parameters
    ----------
    returns : pandas.Series
        Periodic (e.g. daily) returns.
    risk_free_rate : float, optional
        Annual risk-free rate, by default ``0.0``.
    periods_per_year : int, optional
        Annualization factor, by default
        :data:`~equity_statistics.metrics.TRADING_DAYS`.

    Returns
    -------
    float
        ``(annualized mean return - risk_free_rate) / annualized volatility``.
        Returns ``nan`` if the annualized volatility is zero.

    Notes
    -----
    The mean and standard deviation are computed on the periodic returns
    (``ddof=1``), then annualized (mean linearly, volatility by root-time)
    before forming the ratio. This matches the convention of quoting Sharpe on
    an annual basis.
    """
    clean = returns.dropna()
    mean = float(clean.mean())
    std = float(clean.std(ddof=1))
    ann_mean = annualize_return(mean, periods_per_year)
    ann_vol = annualize_volatility(std, periods_per_year)
    if ann_vol == 0.0:
        return float("nan")
    return (ann_mean - risk_free_rate) / ann_vol


@dataclass(frozen=True)
class Portfolio:
    """A portfolio: weights and its annualized risk/return profile.

    Attributes
    ----------
    weights : pandas.Series
        Asset weights, summing to one.
    expected_return : float
        Annualized expected portfolio return ``w' mu``.
    volatility : float
        Annualized portfolio volatility ``sqrt(w' Sigma w)``.
    sharpe : float
        Annualized Sharpe ratio at the risk-free rate used to build it.
    """

    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float


def _as_arrays(
    expected_returns: pd.Series, cov_matrix: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Align expected returns and covariance to a common asset order.

    Parameters
    ----------
    expected_returns : pandas.Series
        Annualized expected returns indexed by ticker.
    cov_matrix : pandas.DataFrame
        Annualized covariance matrix (tickers x tickers).

    Returns
    -------
    tuple
        ``(mu, sigma, assets)`` where ``mu`` is a 1-D array, ``sigma`` is the
        aligned covariance array, and ``assets`` is the ordered ticker list.

    Raises
    ------
    ValueError
        If the two inputs do not share the same set of assets.
    """
    assets = list(expected_returns.index)
    if set(assets) != set(cov_matrix.index) or set(assets) != set(cov_matrix.columns):
        raise ValueError("expected_returns and cov_matrix must share the same assets.")
    mu = expected_returns.loc[assets].to_numpy(dtype=float)
    sigma = cov_matrix.loc[assets, assets].to_numpy(dtype=float)
    return mu, sigma, assets


def _portfolio_stats(
    weights: np.ndarray, mu: np.ndarray, sigma: np.ndarray, risk_free_rate: float
) -> tuple[float, float, float]:
    """Annualized return, volatility, and Sharpe for a weight vector.

    Parameters
    ----------
    weights : numpy.ndarray
        Weight vector.
    mu : numpy.ndarray
        Annualized expected returns.
    sigma : numpy.ndarray
        Annualized covariance matrix.
    risk_free_rate : float
        Annual risk-free rate.

    Returns
    -------
    tuple of float
        ``(expected_return, volatility, sharpe)``.
    """
    ret = float(weights @ mu)
    var = float(weights @ sigma @ weights)
    vol = float(np.sqrt(max(var, 0.0)))
    sharpe = float("nan") if vol == 0.0 else (ret - risk_free_rate) / vol
    return ret, vol, sharpe


def min_variance_portfolio(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    *,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
) -> Portfolio:
    """Global minimum-variance portfolio.

    Parameters
    ----------
    expected_returns : pandas.Series
        Annualized expected returns indexed by ticker (used only to report the
        resulting portfolio return, not in the objective).
    cov_matrix : pandas.DataFrame
        Annualized covariance matrix.
    risk_free_rate : float, optional
        Annual risk-free rate for the reported Sharpe, by default ``0.0``.
    long_only : bool, optional
        If ``True`` (default), constrain weights to be non-negative via
        :func:`scipy.optimize.minimize`. If ``False``, use the closed-form
        solution ``w = Sigma^{-1} 1 / (1' Sigma^{-1} 1)`` (short selling
        allowed).

    Returns
    -------
    Portfolio
        The minimum-variance weights and their annualized profile.
    """
    mu, sigma, assets = _as_arrays(expected_returns, cov_matrix)
    n = len(assets)

    if long_only:
        weights = _solve_long_only(
            n, lambda w: float(w @ sigma @ w), extra_constraints=[]
        )
    else:
        inv = np.linalg.inv(sigma)
        ones = np.ones(n)
        weights = inv @ ones / float(ones @ inv @ ones)

    ret, vol, sharpe = _portfolio_stats(weights, mu, sigma, risk_free_rate)
    return Portfolio(pd.Series(weights, index=assets), ret, vol, sharpe)


def max_sharpe_portfolio(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    *,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
) -> Portfolio:
    """Maximum-Sharpe (tangency) portfolio.

    Parameters
    ----------
    expected_returns : pandas.Series
        Annualized expected returns indexed by ticker.
    cov_matrix : pandas.DataFrame
        Annualized covariance matrix.
    risk_free_rate : float, optional
        Annual risk-free rate, by default ``0.0``.
    long_only : bool, optional
        If ``True`` (default), constrain weights non-negative and maximize the
        Sharpe ratio numerically. If ``False``, use the closed-form tangency
        solution ``w proportional to Sigma^{-1} (mu - r_f)`` normalized to sum
        to one.

    Returns
    -------
    Portfolio
        The maximum-Sharpe weights and their annualized profile.

    Raises
    ------
    ValueError
        If ``long_only=False`` and the entries of ``Sigma^{-1} (mu - r_f)`` do
        not have a positive sum, so no fully-invested maximum exists.

    Notes
    -----
    The numerical solve minimizes the negative Sharpe ratio. The closed-form
    branch can yield negative weights (a short tangency portfolio) when an
    asset's excess return is unattractive relative to its covariance.
    """
    mu, sigma, assets = _as_arrays(expected_returns, cov_matrix)
    n = len(assets)

    if long_only:
        excess = mu - risk_free_rate

        def neg_sharpe(w: np.ndarray) -> float:
            vol = float(np.sqrt(max(w @ sigma @ w, 1e-18)))
            return -float(w @ excess) / vol

        weights = _solve_long_only(n, neg_sharpe, extra_constraints=[])
    else:
        inv = np.linalg.inv(sigma)
        excess = mu - risk_free_rate
        raw = inv @ excess
        denom = float(np.sum(raw))
        # A negative sum would flip the sign of the solution and return the
        # minimum-Sharpe portfolio instead of the maximum.
        if denom <= 0.0 or np.isclose(denom, 0.0):
            raise ValueError(
                "No unique fully-invested tangency portfolio: the assets' excess "
                "returns admit no normalizable Sharpe-maximizing mix."
            )
        weights = raw / denom

    ret, vol, sharpe = _portfolio_stats(weights, mu, sigma, risk_free_rate)
    return Portfolio(pd.Series(weights, index=assets), ret, vol, sharpe)


def _solve_long_only(
    n: int,
    objective: Callable[[NDArray[np.float64]], float],
    extra_constraints: list[dict[str, object]],
) -> NDArray[np.float64]:
    """Minimize ``objective`` over the long-only simplex.

    Parameters
    ----------
    n : int
        Number of assets.
    objective : callable
        Function mapping a weight vector to a scalar to minimize.
    extra_constraints : list of dict
        Additional :func:`scipy.optimize.minimize` constraint dicts (e.g. a
        target-return equality), appended to the budget constraint.

    Returns
    -------
    numpy.ndarray
        The optimal weight vector (non-negative, sums to one).

    Raises
    ------
    RuntimeError
        If the optimizer fails to converge.
    """
    bounds = [(0.0, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}]
    constraints.extend(extra_constraints)
    x0 = np.full(n, 1.0 / n)
    result = optimize.minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Portfolio optimization failed: {result.message}")
    # Clip tiny negative numerical noise and renormalize.
    w = np.clip(result.x, 0.0, None)
    total = float(np.sum(w))
    return w / total if total > 0 else w


def efficient_frontier(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    *,
    n_points: int = 50,
    long_only: bool = True,
) -> pd.DataFrame:
    """Trace the mean-variance efficient frontier.

    Parameters
    ----------
    expected_returns : pandas.Series
        Annualized expected returns indexed by ticker.
    cov_matrix : pandas.DataFrame
        Annualized covariance matrix.
    n_points : int, optional
        Number of target-return levels to solve for, by default ``50``.
    long_only : bool, optional
        If ``True`` (default), restrict to non-negative weights. If ``False``,
        short selling is allowed. The target-return sweep spans
        ``[min(mu), max(mu)]`` in both cases.

    Returns
    -------
    pandas.DataFrame
        Columns ``target_return``, ``volatility``, and ``sharpe`` (at zero
        risk-free rate), one row per frontier point, sorted by target return.

    Notes
    -----
    For each target return ``r*`` the minimum-variance portfolio achieving
    ``w' mu = r*`` (with ``sum(w) = 1``) is found, giving the lowest-risk
    portfolio at that return level. The locus of these points is the efficient
    frontier.
    """
    mu, sigma, _ = _as_arrays(expected_returns, cov_matrix)
    targets = np.linspace(float(mu.min()), float(mu.max()), n_points)

    rows = []
    for target in targets:
        try:
            vol = _min_vol_at_target(mu, sigma, float(target), long_only=long_only)
        except RuntimeError:
            continue
        sharpe = float("nan") if vol == 0.0 else float(target) / vol
        rows.append({"target_return": float(target), "volatility": vol, "sharpe": sharpe})

    out = pd.DataFrame.from_records(rows)
    if not out.empty:
        # Sort by target return: the frontier is single-valued in return, so
        # this is the natural ordering for plotting and avoids the spurious
        # zig-zag that volatility-ordering produces near the minimum-variance
        # vertex (where two returns can share a similar volatility).
        out = out.sort_values("target_return").reset_index(drop=True)
    return out


def _min_vol_at_target(
    mu: np.ndarray, sigma: np.ndarray, target: float, *, long_only: bool
) -> float:
    """Minimum portfolio volatility achievable at a target expected return.

    Parameters
    ----------
    mu : numpy.ndarray
        Annualized expected returns.
    sigma : numpy.ndarray
        Annualized covariance matrix.
    target : float
        Required portfolio expected return ``w' mu``.
    long_only : bool
        Whether to enforce non-negative weights.

    Returns
    -------
    float
        The minimized annualized volatility ``sqrt(w' Sigma w)``.
    """
    n = mu.size

    def objective(w: np.ndarray) -> float:
        return float(w @ sigma @ w)

    target_constraint = {"type": "eq", "fun": lambda w: float(w @ mu) - target}

    if long_only:
        weights = _solve_long_only(n, objective, extra_constraints=[target_constraint])
    else:
        bounds = None
        constraints = [
            {"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0},
            target_constraint,
        ]
        result = optimize.minimize(
            objective,
            np.full(n, 1.0 / n),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if not result.success:
            raise RuntimeError(result.message)
        weights = result.x

    return float(np.sqrt(max(weights @ sigma @ weights, 0.0)))

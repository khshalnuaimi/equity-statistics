"""CAPM beta on returns: full-sample and rolling, with confidence intervals.

Beta measures an asset's systematic (non-diversifiable) sensitivity to the
market. Under the market model

    r_i = alpha + beta * r_m + epsilon,

the slope is

    beta = Cov(r_i, r_m) / Var(r_m).

Both quantities are computed on **returns**, never on price levels: regressing
price on price would pick up the common upward drift and the shared unit root,
not the co-movement of period-to-period changes. A beta above 1 means the asset
amplifies market moves (aggressive); below 1 means it dampens them (defensive);
near 1 means it tracks the market.

The confidence interval comes from the ordinary-least-squares standard error of
the slope, which equals the covariance-ratio beta exactly. With ``n`` paired
observations and residual variance ``s_e^2`` (using ``df = n - 2`` for the two
fitted parameters), the slope standard error is

    se(beta) = s_e / sqrt( sum( (r_m - mean(r_m))^2 ) ),

and the interval is ``beta +/- t_{alpha/2, n-2} * se(beta)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class BetaEstimate:
    """A CAPM beta estimate with its OLS-based confidence interval.

    Attributes
    ----------
    beta : float
        Slope of asset returns on market returns,
        ``Cov(r_i, r_m) / Var(r_m)``.
    alpha : float
        Intercept of the market-model regression (per-period).
    lower, upper : float
        Confidence-interval bounds for ``beta``.
    confidence : float
        Nominal confidence level.
    n : int
        Number of paired observations.
    df : int
        Residual degrees of freedom (``n - 2``).
    standard_error : float
        Standard error of the slope estimate.
    t_critical : float
        Critical value ``t_{alpha/2, df}``.
    r_squared : float
        Coefficient of determination of the market-model fit.
    """

    beta: float
    alpha: float
    lower: float
    upper: float
    confidence: float
    n: int
    df: int
    standard_error: float
    t_critical: float
    r_squared: float

    def interpretation(self) -> str:
        """Plain-language reading of the beta point estimate.

        Returns
        -------
        str
            ``"aggressive"`` if ``beta > 1``, ``"defensive"`` if ``beta < 1``,
            else ``"market-neutral"`` (beta essentially 1).
        """
        if self.beta > 1.0:
            return "aggressive"
        if self.beta < 1.0:
            return "defensive"
        return "market-neutral"


def _align(stock: pd.Series, market: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Align two return series on their common dates and drop missing rows.

    Parameters
    ----------
    stock, market : pandas.Series
        Return series indexed by date.

    Returns
    -------
    tuple of numpy.ndarray
        ``(y, x)`` arrays of asset and market returns over the shared,
        complete-case dates.

    Raises
    ------
    ValueError
        If fewer than three overlapping observations remain.
    """
    joined = pd.concat([stock, market], axis=1, join="inner").dropna()
    if joined.shape[0] < 3:
        raise ValueError(
            "Need at least 3 overlapping observations to estimate beta with a CI."
        )
    y = joined.iloc[:, 0].to_numpy(dtype=float)
    x = joined.iloc[:, 1].to_numpy(dtype=float)
    return y, x


def beta(
    stock: pd.Series, market: pd.Series, confidence: float = 0.95
) -> BetaEstimate:
    """Full-sample CAPM beta of an asset against the market, with a CI.

    Parameters
    ----------
    stock : pandas.Series
        Asset returns indexed by date.
    market : pandas.Series
        Market (index) returns indexed by date.
    confidence : float, optional
        Confidence level for the interval, by default ``0.95``.

    Returns
    -------
    BetaEstimate
        Point estimate, interval, and regression diagnostics.

    Raises
    ------
    ValueError
        If ``confidence`` is out of range or there is insufficient overlap.

    Notes
    -----
    The slope is computed both ways and they agree by construction: the
    covariance ratio ``Cov(r_i, r_m) / Var(r_m)`` equals the OLS slope. The
    confidence interval uses the OLS residual standard error with
    ``df = n - 2``.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")

    y, x = _align(stock, market)
    n = y.size
    df = n - 2

    x_mean = x.mean()
    y_mean = y.mean()

    # Beta is undefined when the market has (essentially) no variation; reject
    # explicitly rather than divide by zero. The tolerance guards against a
    # vanishing but non-zero sum of squares from floating-point residue on a
    # constant series.
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= np.finfo(float).eps * max(1.0, float(np.sum(x**2))):
        raise ValueError("Market returns must have non-zero variance to estimate beta.")

    # Slope via the covariance ratio (the CAPM beta definition). ddof cancels.
    cov = np.cov(y, x, ddof=1)
    beta_hat = float(cov[0, 1] / cov[1, 1])

    alpha_hat = float(y_mean - beta_hat * x_mean)

    # Residual standard error and slope SE from the OLS fit.
    fitted = alpha_hat + beta_hat * x
    residuals = y - fitted
    s_e_sq = float(np.sum(residuals**2) / df)
    se_beta = float(np.sqrt(s_e_sq / sxx))

    ss_tot = float(np.sum((y - y_mean) ** 2))
    ss_res = float(np.sum(residuals**2))
    r_squared = float("nan") if ss_tot == 0.0 else 1.0 - ss_res / ss_tot

    alpha_level = 1.0 - confidence
    t_crit = float(stats.t.ppf(1.0 - alpha_level / 2.0, df))
    half = t_crit * se_beta

    return BetaEstimate(
        beta=beta_hat,
        alpha=alpha_hat,
        lower=beta_hat - half,
        upper=beta_hat + half,
        confidence=confidence,
        n=n,
        df=df,
        standard_error=se_beta,
        t_critical=t_crit,
        r_squared=r_squared,
    )


def rolling_beta(
    stock: pd.Series,
    market: pd.Series,
    window: int = 60,
    *,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Rolling-window CAPM beta over time.

    Parameters
    ----------
    stock : pandas.Series
        Asset returns indexed by date.
    market : pandas.Series
        Market returns indexed by date.
    window : int, optional
        Number of trading days per window, by default ``60``.
    min_periods : int, optional
        Minimum non-null observations required to emit a beta. Defaults to
        ``window`` (full windows only).

    Returns
    -------
    pandas.DataFrame
        Indexed by date (the right edge of each window) with a single column
        ``beta``. Windows with insufficient data yield ``NaN``.

    Raises
    ------
    ValueError
        If ``window`` is smaller than 2.

    Notes
    -----
    Beta within each window is the rolling covariance of asset and market
    returns divided by the rolling variance of market returns, both with
    ``ddof=1``. The series are inner-joined on common dates first.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}.")
    if min_periods is None:
        min_periods = window

    joined = pd.concat([stock, market], axis=1, join="inner")
    joined.columns = ["stock", "market"]

    roll = joined.rolling(window=window, min_periods=min_periods)
    cov = roll.cov()  # MultiIndex (date, var) x var
    cov_sm = cov.xs("stock", level=1)["market"]

    # Compute the market variance on the SAME complete-pair sample that the
    # rolling covariance uses, so numerator and denominator never disagree when
    # one series has a gap inside the window.
    complete_pairs = joined[["stock", "market"]].notna().all(axis=1)
    market_complete = joined["market"].where(complete_pairs)
    var_m = market_complete.rolling(window=window, min_periods=min_periods).var(ddof=1)

    beta_series = cov_sm / var_m
    return beta_series.to_frame("beta")

"""Exploratory analysis: summary statistics and (co)variance structure.

Helpers here describe the marginal and joint behaviour of a return panel:
per-asset moments (mean, volatility, skew, kurtosis, annualized figures) and
the annualized covariance / correlation matrices used downstream by the CAPM
and portfolio modules.
"""

from __future__ import annotations

import pandas as pd
from scipy import stats

from .metrics import (
    TRADING_DAYS,
    annualize_covariance_matrix,
    annualize_return,
    annualize_volatility,
)


def summary_stats(
    returns: pd.DataFrame, *, periods_per_year: int = TRADING_DAYS
) -> pd.DataFrame:
    """Per-asset summary statistics for a return panel.

    Parameters
    ----------
    returns : pandas.DataFrame
        Daily returns (dates x tickers).
    periods_per_year : int, optional
        Annualization factor, by default :data:`~equity_statistics.metrics.TRADING_DAYS`.

    Returns
    -------
    pandas.DataFrame
        One row per ticker with columns: ``n`` (non-null count), ``mean``,
        ``std``, ``skew``, ``excess_kurtosis`` (Fisher; normal = 0), ``min``,
        ``max``, ``ann_return`` and ``ann_volatility``.

    Notes
    -----
    Sample standard deviation uses ``ddof=1``. Skewness and excess kurtosis are
    computed with :func:`scipy.stats.skew` / :func:`scipy.stats.kurtosis`
    (bias-uncorrected, Fisher definition) on the non-null observations per
    column, matching the convention reported in most descriptive return
    studies.
    """
    rows = {}
    for col in returns.columns:
        series = returns[col].dropna()
        mean = float(series.mean())
        std = float(series.std(ddof=1))
        rows[col] = {
            "n": int(series.shape[0]),
            "mean": mean,
            "std": std,
            "skew": float(stats.skew(series, bias=True)),
            "excess_kurtosis": float(stats.kurtosis(series, fisher=True, bias=True)),
            "min": float(series.min()),
            "max": float(series.max()),
            "ann_return": annualize_return(mean, periods_per_year),
            "ann_volatility": annualize_volatility(std, periods_per_year),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def covariance_matrix(
    returns: pd.DataFrame, *, annualized: bool = True, periods_per_year: int = TRADING_DAYS
) -> pd.DataFrame:
    """Sample covariance matrix of returns.

    Parameters
    ----------
    returns : pandas.DataFrame
        Daily returns (dates x tickers).
    annualized : bool, optional
        If ``True`` (default), scale the daily covariance to annual units
        (linear in time). If ``False``, return the daily covariance.
    periods_per_year : int, optional
        Annualization factor, by default :data:`~equity_statistics.metrics.TRADING_DAYS`.

    Returns
    -------
    pandas.DataFrame
        Square covariance matrix (tickers x tickers). Pairwise complete
        observations are used (``pandas`` default), so missing data does not
        zero out an entire column.
    """
    cov = returns.cov()
    if annualized:
        cov = annualize_covariance_matrix(cov, periods_per_year)
    return cov


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix of returns.

    Parameters
    ----------
    returns : pandas.DataFrame
        Daily returns (dates x tickers).

    Returns
    -------
    pandas.DataFrame
        Square correlation matrix (tickers x tickers). Correlation is scale
        invariant, so annualization does not change it.
    """
    return returns.corr()

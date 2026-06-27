"""Shared annualization constants and helpers.

The single source of truth for time-scaling conventions used across the
toolkit. Daily statistics are annualized assuming ``TRADING_DAYS`` trading
days per year. Returns scale linearly with time; volatility (a standard
deviation) scales with the square root of time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Conventional number of trading days in a calendar year. Used to annualize
#: daily means (linear scaling) and daily volatilities (square-root scaling).
TRADING_DAYS: int = 252


def annualize_return(mean_daily_return: float, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualize a mean periodic (simple) return by linear scaling.

    Parameters
    ----------
    mean_daily_return : float
        Mean return over one period (e.g. one trading day).
    periods_per_year : int, optional
        Number of periods in a year, by default :data:`TRADING_DAYS`.

    Returns
    -------
    float
        The annualized mean return, ``mean_daily_return * periods_per_year``.

    Notes
    -----
    This applies the standard arithmetic (linear) annualization. It does not
    compound; for log returns this is exact under additivity, and for simple
    returns it is the conventional first-order approximation used in
    mean-variance analysis.
    """
    return mean_daily_return * periods_per_year


def annualize_volatility(
    daily_volatility: float, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualize a periodic volatility by square-root-of-time scaling.

    Parameters
    ----------
    daily_volatility : float
        Standard deviation of returns over one period.
    periods_per_year : int, optional
        Number of periods in a year, by default :data:`TRADING_DAYS`.

    Returns
    -------
    float
        The annualized volatility, ``daily_volatility * sqrt(periods_per_year)``.
    """
    return daily_volatility * np.sqrt(periods_per_year)


def annualize_covariance_matrix(
    cov: pd.DataFrame, periods_per_year: int = TRADING_DAYS
) -> pd.DataFrame:
    """Annualize a periodic covariance matrix by linear scaling.

    A covariance has units of return-squared, so it scales linearly with the
    number of periods (the variance of a sum of ``n`` independent increments
    is ``n`` times the per-period variance).

    Parameters
    ----------
    cov : pandas.DataFrame
        Periodic (e.g. daily) covariance matrix.
    periods_per_year : int, optional
        Number of periods in a year, by default :data:`TRADING_DAYS`.

    Returns
    -------
    pandas.DataFrame
        The annualized covariance matrix.
    """
    return cov * periods_per_year

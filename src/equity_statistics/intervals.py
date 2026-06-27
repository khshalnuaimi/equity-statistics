"""Interval estimation: quarterly aggregation and t-based confidence intervals.

The workflow is: aggregate daily returns into calendar quarters (mean and
sample variance of daily returns within each quarter, plus the day count),
then place a Student-t confidence interval around each quarter's mean daily
return.

The interval for a mean estimated from ``n`` observations with sample standard
deviation ``s`` is

    mu_hat +/- t_{alpha/2, df} * s / sqrt(n),   df = n - 1,

where ``t_{alpha/2, df}`` is the upper-``alpha/2`` critical value of the
Student-t distribution with ``df`` degrees of freedom and ``s / sqrt(n)`` is
the standard error of the mean. We use the t-distribution (not the normal)
because the population variance is unknown and estimated from the same sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class ConfidenceInterval:
    """A two-sided confidence interval for a mean.

    Attributes
    ----------
    mean : float
        Point estimate (sample mean).
    lower, upper : float
        Interval bounds.
    confidence : float
        Nominal confidence level, e.g. ``0.95``.
    n : int
        Number of observations the estimate is based on.
    df : int
        Degrees of freedom (``n - 1``).
    standard_error : float
        Standard error of the mean, ``s / sqrt(n)``.
    t_critical : float
        Critical value ``t_{alpha/2, df}`` used to build the interval.
    """

    mean: float
    lower: float
    upper: float
    confidence: float
    n: int
    df: int
    standard_error: float
    t_critical: float


def t_confidence_interval(
    sample: np.ndarray | pd.Series, confidence: float = 0.95
) -> ConfidenceInterval:
    """Two-sided Student-t confidence interval for a sample mean.

    Parameters
    ----------
    sample : numpy.ndarray or pandas.Series
        One-dimensional sample of observations. ``NaN`` values are dropped.
    confidence : float, optional
        Confidence level in ``(0, 1)``, by default ``0.95``.

    Returns
    -------
    ConfidenceInterval
        The point estimate, bounds, and the ingredients used to build them.

    Raises
    ------
    ValueError
        If ``confidence`` is not in ``(0, 1)`` or the sample has fewer than two
        observations (degrees of freedom would be non-positive).

    Notes
    -----
    With ``alpha = 1 - confidence``, the half-width is
    ``t_{alpha/2, df} * s / sqrt(n)`` where ``s`` uses ``ddof=1`` and
    ``df = n - 1``. The critical value is obtained from
    :func:`scipy.stats.t.ppf` evaluated at ``1 - alpha/2``.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")

    arr = np.asarray(sample, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = arr.size
    if n < 2:
        raise ValueError(
            f"Need at least 2 observations for a t-interval, got {n}."
        )

    df = n - 1
    mean = float(arr.mean())
    std = float(arr.std(ddof=1))
    se = std / np.sqrt(n)

    alpha = 1.0 - confidence
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    half_width = t_crit * se

    return ConfidenceInterval(
        mean=mean,
        lower=mean - half_width,
        upper=mean + half_width,
        confidence=confidence,
        n=n,
        df=df,
        standard_error=se,
        t_critical=t_crit,
    )


def quarterly_aggregate(returns: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily returns into per-quarter mean, variance, and count.

    Parameters
    ----------
    returns : pandas.Series or pandas.DataFrame
        Daily returns indexed by a :class:`~pandas.DatetimeIndex`. A
        ``DataFrame`` is aggregated column by column with the ticker added as a
        level.

    Returns
    -------
    pandas.DataFrame
        For a ``Series``: indexed by quarter (``PeriodIndex``, freq ``Q``) with
        columns ``mean``, ``var`` (sample variance, ``ddof=1``), ``n`` (days).
        For a ``DataFrame``: a long frame with columns
        ``ticker``, ``quarter``, ``mean``, ``var``, ``n``.

    Raises
    ------
    TypeError
        If the index is not a :class:`~pandas.DatetimeIndex`.
    """
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("returns must be indexed by a DatetimeIndex.")

    if isinstance(returns, pd.Series):
        return _quarterly_series(returns)

    frames = []
    for col in returns.columns:
        per_q = _quarterly_series(returns[col]).reset_index()
        per_q.insert(0, "ticker", col)
        frames.append(per_q)
    out = pd.concat(frames, ignore_index=True)
    return out


def _quarterly_series(series: pd.Series) -> pd.DataFrame:
    """Per-quarter mean / variance / count for a single return series.

    Parameters
    ----------
    series : pandas.Series
        Daily returns indexed by date.

    Returns
    -------
    pandas.DataFrame
        Indexed by quarter (``PeriodIndex``) with columns ``mean``, ``var``,
        ``n``. Variance uses ``ddof=1``; ``var`` is ``NaN`` for any quarter
        with a single observation.
    """
    clean = series.dropna()
    quarters = pd.PeriodIndex(clean.index, freq="Q")
    grouper = clean.groupby(quarters)
    agg = grouper.agg(["mean", "var", "count"])
    agg.columns = ["mean", "var", "n"]
    agg.index.name = "quarter"
    agg["n"] = agg["n"].astype(int)
    return agg


def quarterly_confidence_intervals(
    returns: pd.Series, confidence: float = 0.95
) -> pd.DataFrame:
    """Per-quarter t-confidence intervals around the mean daily return.

    Parameters
    ----------
    returns : pandas.Series
        Daily returns for one asset, indexed by date.
    confidence : float, optional
        Confidence level, by default ``0.95``.

    Returns
    -------
    pandas.DataFrame
        Indexed by quarter with columns ``mean``, ``lower``, ``upper``, ``n``,
        ``df``, ``standard_error``, ``t_critical``, ``confidence``. Quarters
        with fewer than two trading days are skipped.

    Notes
    -----
    Each quarter is treated as an independent sample of daily returns; the
    interval uses that quarter's own ``n``, sample standard deviation, and
    ``df = n - 1``.
    """
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("returns must be indexed by a DatetimeIndex.")

    clean = returns.dropna()
    quarters = pd.PeriodIndex(clean.index, freq="Q")
    records = []
    for quarter, group in clean.groupby(quarters):
        if group.shape[0] < 2:
            continue
        ci = t_confidence_interval(group.to_numpy(), confidence=confidence)
        records.append(
            {
                "quarter": quarter,
                "mean": ci.mean,
                "lower": ci.lower,
                "upper": ci.upper,
                "n": ci.n,
                "df": ci.df,
                "standard_error": ci.standard_error,
                "t_critical": ci.t_critical,
                "confidence": ci.confidence,
            }
        )

    out = pd.DataFrame.from_records(records)
    if not out.empty:
        out = out.set_index("quarter")
    return out

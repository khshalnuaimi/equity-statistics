"""Hypothesis testing on mean returns via Student-t tests.

Two families are provided:

* **One-sample** tests of a single asset's mean return against a hypothesized
  value ``mu_0`` (default 0). The classic question "is the mean daily return
  significantly greater than zero?" is the one-sided ``alternative="greater"``
  case.
* **Two-sample** tests comparing the mean returns of two assets, with an option
  for Welch's correction (unequal variances), which is the safer default for
  financial series whose volatilities differ.

All p-values and statistics come from :mod:`scipy.stats` to avoid re-deriving
tail probabilities by hand. The decision rule rejects ``H0`` when the (already
one- or two-sided) p-value is below the chosen significance level ``alpha``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

#: Allowed alternative-hypothesis directions.
_ALTERNATIVES = ("two-sided", "greater", "less")


@dataclass(frozen=True)
class TTestResult:
    """Outcome of a t-test.

    Attributes
    ----------
    statistic : float
        The t statistic.
    p_value : float
        P-value already adjusted for ``alternative``.
    df : float
        Degrees of freedom used (may be fractional for Welch's test).
    alternative : str
        One of ``"two-sided"``, ``"greater"``, ``"less"``.
    alpha : float
        Significance level used for the decision.
    reject_null : bool
        ``True`` if ``p_value < alpha``.
    null_value : float
        The hypothesized value ``mu_0`` (one-sample) or mean difference
        (two-sample), recorded for transparency.
    """

    statistic: float
    p_value: float
    df: float
    alternative: str
    alpha: float
    reject_null: bool
    null_value: float

    def decision(self) -> str:
        """Human-readable reject/fail-to-reject statement.

        Returns
        -------
        str
            A sentence reporting the decision at the chosen ``alpha``.
        """
        verb = "reject" if self.reject_null else "fail to reject"
        return f"{verb} H0 at alpha = {self.alpha:g} (p = {self.p_value:.4g})"


def _check_alternative(alternative: str) -> None:
    """Validate the ``alternative`` argument.

    Parameters
    ----------
    alternative : str
        Candidate direction.

    Raises
    ------
    ValueError
        If not one of :data:`_ALTERNATIVES`.
    """
    if alternative not in _ALTERNATIVES:
        raise ValueError(
            f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}."
        )


def one_sample_ttest(
    sample: np.ndarray | pd.Series,
    mu_0: float = 0.0,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> TTestResult:
    """One-sample t-test of a mean against ``mu_0``.

    Parameters
    ----------
    sample : numpy.ndarray or pandas.Series
        Observations (e.g. daily returns). ``NaN`` values are dropped.
    mu_0 : float, optional
        Hypothesized population mean under ``H0``, by default ``0.0``.
    alternative : {"two-sided", "greater", "less"}, optional
        Direction of the alternative hypothesis, by default ``"two-sided"``.
        ``"greater"`` tests ``H1: mu > mu_0`` (so ``H0: mu <= mu_0``);
        ``"less"`` tests ``H1: mu < mu_0``.
    alpha : float, optional
        Significance level, by default ``0.05``.

    Returns
    -------
    TTestResult
        Statistic, directional p-value, df (``n - 1``), and decision.

    Raises
    ------
    ValueError
        If ``alternative`` is invalid or fewer than two observations remain.

    Notes
    -----
    Delegates to :func:`scipy.stats.ttest_1samp`, which applies the directional
    correction internally via its own ``alternative`` argument.
    """
    _check_alternative(alternative)
    arr = np.asarray(sample, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 2:
        raise ValueError(f"Need at least 2 observations, got {arr.size}.")

    res = stats.ttest_1samp(arr, popmean=mu_0, alternative=alternative)
    df = float(arr.size - 1)
    p_value = float(res.pvalue)
    return TTestResult(
        statistic=float(res.statistic),
        p_value=p_value,
        df=df,
        alternative=alternative,
        alpha=alpha,
        reject_null=p_value < alpha,
        null_value=mu_0,
    )


def two_sample_ttest(
    sample_a: np.ndarray | pd.Series,
    sample_b: np.ndarray | pd.Series,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    equal_var: bool = False,
) -> TTestResult:
    """Two-sample t-test comparing the means of two return series.

    Parameters
    ----------
    sample_a, sample_b : numpy.ndarray or pandas.Series
        The two samples. ``NaN`` values are dropped independently.
    alternative : {"two-sided", "greater", "less"}, optional
        ``"greater"`` tests ``H1: mean(a) > mean(b)``. Default ``"two-sided"``.
    alpha : float, optional
        Significance level, by default ``0.05``.
    equal_var : bool, optional
        If ``False`` (default), use Welch's t-test (unequal variances, the
        robust choice for return series). If ``True``, assume equal variances
        and pool.

    Returns
    -------
    TTestResult
        Statistic, directional p-value, df, and decision. ``null_value`` is the
        hypothesized mean difference (``0.0``).

    Raises
    ------
    ValueError
        If ``alternative`` is invalid or either sample has fewer than two
        observations.

    Notes
    -----
    Delegates to :func:`scipy.stats.ttest_ind`. For Welch's test the reported
    ``df`` is the Welch-Satterthwaite fractional degrees of freedom; for the
    pooled test it is ``n_a + n_b - 2``.
    """
    _check_alternative(alternative)
    a = np.asarray(sample_a, dtype=float)
    a = a[~np.isnan(a)]
    b = np.asarray(sample_b, dtype=float)
    b = b[~np.isnan(b)]
    if a.size < 2 or b.size < 2:
        raise ValueError(
            f"Each sample needs >= 2 observations, got {a.size} and {b.size}."
        )

    res = stats.ttest_ind(a, b, equal_var=equal_var, alternative=alternative)
    df = float(getattr(res, "df", a.size + b.size - 2))
    p_value = float(res.pvalue)
    return TTestResult(
        statistic=float(res.statistic),
        p_value=p_value,
        df=df,
        alternative=alternative,
        alpha=alpha,
        reject_null=p_value < alpha,
        null_value=0.0,
    )

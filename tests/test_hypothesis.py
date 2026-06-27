"""Tests for hypothesis testing on mean returns."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from equity_statistics.hypothesis import one_sample_ttest, two_sample_ttest


def test_one_sample_matches_scipy():
    """One-sample statistic and p-value match scipy on the same data."""
    rng = np.random.default_rng(0)
    sample = rng.normal(0.001, 0.02, size=250)
    res = one_sample_ttest(sample, mu_0=0.0, alternative="two-sided", alpha=0.05)
    ref = stats.ttest_1samp(sample, 0.0, alternative="two-sided")
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.df == sample.size - 1


def test_one_sided_p_is_half_of_two_sided_when_consistent():
    """For a positive mean, the greater-than p equals half the two-sided p."""
    rng = np.random.default_rng(1)
    sample = rng.normal(0.005, 0.01, size=300)  # clearly positive mean
    two = one_sample_ttest(sample, 0.0, alternative="two-sided")
    greater = one_sample_ttest(sample, 0.0, alternative="greater")
    assert greater.p_value == pytest.approx(two.p_value / 2.0, rel=1e-6)
    # And the directional p must be the smaller (more powerful) one here.
    assert greater.p_value < two.p_value


def test_one_sided_less_matches_scipy_and_wrong_sign():
    """Check the 'less' alternative and a wrong-sign one-sided test.

    The 'less' alternative matches scipy on a negative-mean sample, and asking
    'greater' on that same sample yields a large p-value (no rejection).
    """
    rng = np.random.default_rng(5)
    sample = rng.normal(-0.005, 0.01, size=300)  # clearly negative mean
    less = one_sample_ttest(sample, 0.0, alternative="less", alpha=0.05)
    ref = stats.ttest_1samp(sample, 0.0, alternative="less")
    assert less.statistic == pytest.approx(ref.statistic)
    assert less.p_value == pytest.approx(ref.pvalue)
    assert less.reject_null is True  # negative mean rejects H0: mean >= 0

    # Wrong-sign one-sided test on the same negative-mean sample: asking
    # 'greater' must NOT reject and must carry a large (>0.5) p-value.
    greater = one_sample_ttest(sample, 0.0, alternative="greater", alpha=0.05)
    assert greater.reject_null is False
    assert greater.p_value > 0.5


def test_decision_threshold_at_alpha():
    """reject_null flips exactly at the alpha boundary."""
    rng = np.random.default_rng(2)
    # Strong positive signal -> reject H0: mean <= 0.
    strong = rng.normal(0.01, 0.005, size=400)
    res = one_sample_ttest(strong, 0.0, alternative="greater", alpha=0.05)
    assert res.reject_null is True
    assert "reject H0" in res.decision()

    # Zero-mean noise -> should not reject at 5%.
    null = rng.normal(0.0, 0.01, size=400)
    res0 = one_sample_ttest(null, 0.0, alternative="greater", alpha=0.05)
    assert res0.reject_null == (res0.p_value < 0.05)


def test_two_sample_welch_matches_scipy():
    """Welch two-sample test matches scipy, including fractional df."""
    rng = np.random.default_rng(3)
    a = rng.normal(0.002, 0.02, size=180)
    b = rng.normal(0.000, 0.04, size=220)  # different variance and size
    res = two_sample_ttest(a, b, alternative="two-sided", equal_var=False)
    ref = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.df == pytest.approx(float(ref.df))


def test_two_sample_pooled_df():
    """Pooled two-sample df equals n_a + n_b - 2."""
    rng = np.random.default_rng(4)
    a = rng.normal(0.0, 0.01, size=50)
    b = rng.normal(0.0, 0.01, size=70)
    res = two_sample_ttest(a, b, equal_var=True)
    assert res.df == pytest.approx(50 + 70 - 2)


def test_invalid_inputs():
    """Bad alternative and tiny samples raise ValueError."""
    with pytest.raises(ValueError):
        one_sample_ttest(np.array([0.1, 0.2, 0.3]), alternative="bigger")
    with pytest.raises(ValueError):
        one_sample_ttest(np.array([0.1]))
    with pytest.raises(ValueError):
        two_sample_ttest(np.array([0.1]), np.array([0.2, 0.3]))

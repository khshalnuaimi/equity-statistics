"""Tests for return computation and missing-data policy.

These tests avoid the network: they build synthetic price frames and exercise
the pure return-computation logic directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from equity_statistics.data import to_returns


def _prices() -> pd.DataFrame:
    idx = pd.bdate_range("2022-01-03", periods=6)
    return pd.DataFrame(
        {
            "AAA": [100.0, 101.0, 99.0, 102.0, 102.0, 105.0],
            "BBB": [50.0, 50.5, 51.0, 50.0, 49.0, 49.5],
        },
        index=idx,
    )


def test_simple_returns_values():
    """Simple returns equal P_t / P_{t-1} - 1, with the first row dropped."""
    prices = _prices()
    rets = to_returns(prices, kind="simple")
    assert len(rets) == len(prices) - 1  # no leading NaN row retained
    expected_first = 101.0 / 100.0 - 1.0
    assert rets["AAA"].iloc[0] == pytest.approx(expected_first)
    # Cross-check the whole column against pandas.
    manual = prices["AAA"].pct_change(fill_method=None).iloc[1:]
    assert np.allclose(rets["AAA"].to_numpy(), manual.to_numpy())


def test_log_returns_values():
    """Log returns equal ln(P_t) - ln(P_{t-1})."""
    prices = _prices()
    rets = to_returns(prices, kind="log")
    expected_first = np.log(101.0) - np.log(100.0)
    assert rets["AAA"].iloc[0] == pytest.approx(expected_first)
    manual = np.log(prices["BBB"]).diff().iloc[1:]
    assert np.allclose(rets["BBB"].to_numpy(), manual.to_numpy())


def test_no_leading_nan_fabrication():
    """The returned frame has no all-NaN leading row (no fabrication)."""
    prices = _prices()
    for kind in ("simple", "log"):
        rets = to_returns(prices, kind=kind)
        assert not rets.iloc[0].isna().all()
        assert rets.index[0] == prices.index[1]


def test_interior_gap_yields_nan_not_carry_forward():
    """An interior price gap produces a NaN return, not a stale carry-forward."""
    prices = _prices()
    prices.loc[prices.index[2], "AAA"] = np.nan  # gap on day 3
    rets = to_returns(prices, kind="simple")
    # The return INTO the gap and OUT of the gap are both NaN; no fabricated
    # zero-return from carrying the previous price forward.
    gap_returns = rets["AAA"].isna().sum()
    assert gap_returns >= 1
    # The non-gap asset is unaffected.
    assert rets["BBB"].isna().sum() == 0


def test_invalid_kind():
    """An unknown return kind raises ValueError."""
    with pytest.raises(ValueError):
        to_returns(_prices(), kind="geometric")

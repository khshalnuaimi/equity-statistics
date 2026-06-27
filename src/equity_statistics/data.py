"""Public market data: fetch, cache, and return computation.

Prices are pulled from Yahoo Finance via :mod:`yfinance`. To keep the study
reproducible and offline-friendly, every fetch is cached to disk under a
content-addressed key (a hash of tickers + date range + price field). A cached
parquet is reused on the next call with identical parameters; set
``read_only=True`` to forbid network access entirely and fail loudly if the
cache is missing.

Missing-data policy
-------------------
We never fabricate prices. Adjusted-close series are aligned on the union of
trading dates and missing interior values are left as ``NaN`` rather than
forward/back-filled. Return computation uses ``fill_method=None`` so a gap
produces a ``NaN`` return (not a stale carried-forward price), and the leading
``NaN`` row that ``pct_change``/``diff`` necessarily produce is dropped. No
synthetic leading or trailing observations are ever inserted.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

#: Default on-disk cache location for fetched price panels.
DEFAULT_CACHE_DIR = Path("data") / "cache"


def _cache_key(
    tickers: tuple[str, ...], start: str, end: str, price_field: str
) -> str:
    """Build a deterministic content-addressed cache key.

    Parameters
    ----------
    tickers : tuple of str
        Sorted, upper-cased ticker symbols.
    start, end : str
        ISO date bounds.
    price_field : str
        Yahoo price field used (e.g. ``"Close"``).

    Returns
    -------
    str
        A 16-character hex digest uniquely identifying the request.
    """
    payload = "|".join((",".join(tickers), start, end, price_field))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def fetch_prices(
    tickers: list[str] | tuple[str, ...],
    start: str,
    end: str,
    *,
    price_field: str = "Close",
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    read_only: bool = False,
) -> pd.DataFrame:
    """Fetch (or load from cache) a panel of daily adjusted prices.

    Parameters
    ----------
    tickers : list or tuple of str
        Ticker symbols, e.g. ``["MSFT", "CVX"]``. Order is normalized; the
        returned frame's columns follow the de-duplicated sorted order.
    start, end : str
        Inclusive start and exclusive end dates in ``YYYY-MM-DD`` form, passed
        through to :func:`yfinance.download`.
    price_field : str, optional
        Which Yahoo price column to keep, by default ``"Close"`` (which is
        auto-adjusted for splits and dividends when ``auto_adjust=True``).
    cache_dir : pathlib.Path or str, optional
        Directory for the parquet cache, by default :data:`DEFAULT_CACHE_DIR`.
    read_only : bool, optional
        If ``True``, never hit the network: load from cache or raise
        :class:`FileNotFoundError`. Useful for deterministic CI/tests.

    Returns
    -------
    pandas.DataFrame
        Wide frame indexed by date with one column per ticker. Interior gaps
        are left as ``NaN`` (no fabrication).

    Raises
    ------
    FileNotFoundError
        If ``read_only`` is set and no cached panel exists for the request.
    ValueError
        If the download returns no data for the requested window.
    """
    norm = tuple(sorted({t.strip().upper() for t in tickers}))
    cache_dir = Path(cache_dir)
    key = _cache_key(norm, start, end, price_field)
    cache_path = cache_dir / f"prices_{key}.parquet"

    if cache_path.exists():
        return pd.read_parquet(cache_path)

    if read_only:
        raise FileNotFoundError(
            f"No cached price panel at {cache_path} and read_only=True. "
            "Re-run with network access to populate the cache."
        )

    import yfinance as yf

    raw = yf.download(
        list(norm),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    if raw is None or raw.empty:
        raise ValueError(
            f"yfinance returned no data for {norm} over [{start}, {end})."
        )

    prices = _extract_field(raw, norm, price_field)
    prices = prices.sort_index()
    prices.index.name = "Date"

    cache_dir.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(cache_path)
    return prices


def _extract_field(
    raw: pd.DataFrame, tickers: tuple[str, ...], price_field: str
) -> pd.DataFrame:
    """Reduce a (possibly multi-index) yfinance frame to one price field.

    Parameters
    ----------
    raw : pandas.DataFrame
        Output of :func:`yfinance.download`.
    tickers : tuple of str
        Requested tickers (normalized).
    price_field : str
        The price column to select, e.g. ``"Close"``.

    Returns
    -------
    pandas.DataFrame
        Wide price frame with one column per ticker, columns ordered to match
        ``tickers``.
    """
    if isinstance(raw.columns, pd.MultiIndex):
        # group_by="column" => level 0 is the field, level 1 is the ticker.
        selected = raw[price_field]
        # A single requested ticker collapses the selection to a Series.
        field = selected.to_frame(tickers[0]) if isinstance(selected, pd.Series) else selected
    else:
        # Single ticker without a MultiIndex: a flat OHLCV frame.
        field = raw[[price_field]].copy()
        field.columns = pd.Index([tickers[0]])

    present = [t for t in tickers if t in field.columns]
    return field[present]


def to_returns(
    prices: pd.DataFrame, *, kind: str = "simple"
) -> pd.DataFrame:
    """Compute daily returns from a price panel.

    Parameters
    ----------
    prices : pandas.DataFrame
        Wide price frame (dates x tickers).
    kind : {"simple", "log"}, optional
        ``"simple"`` returns ``P_t / P_{t-1} - 1``; ``"log"`` returns
        ``ln(P_t) - ln(P_{t-1})``. Default ``"simple"``.

    Returns
    -------
    pandas.DataFrame
        Returns frame with the (necessarily ``NaN``) first row dropped.

    Raises
    ------
    ValueError
        If ``kind`` is not ``"simple"`` or ``"log"``.

    Notes
    -----
    ``pct_change`` is called with ``fill_method=None`` so an interior price gap
    yields a ``NaN`` return rather than silently carrying the last price
    forward. Only the leading all-``NaN`` row produced by differencing is
    dropped; interior ``NaN`` returns are preserved to keep the policy honest.
    """
    if kind == "simple":
        rets = prices.pct_change(fill_method=None)
    elif kind == "log":
        log_prices = pd.DataFrame(
            np.log(prices.to_numpy()), index=prices.index, columns=prices.columns
        )
        rets = log_prices.diff()
    else:
        raise ValueError(f"kind must be 'simple' or 'log', got {kind!r}.")

    # Drop only the leading row created by differencing (it is all-NaN by
    # construction); keep any interior NaNs that reflect genuine gaps.
    return rets.iloc[1:]

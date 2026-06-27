r"""End-to-end equity-statistics study on a configurable basket of tickers.

Fetches public daily prices from Yahoo Finance, runs every analysis in the
toolkit (EDA, quarterly t-confidence intervals, CAPM beta, hypothesis tests,
Sharpe ratios and the Markowitz efficient frontier), prints tables to stdout,
and saves three figures to ``examples/outputs/``.

Examples
--------
Run on the default basket and date range::

    uv run python examples/run_analysis.py

Customize the basket, market proxy, and window::

    uv run python examples/run_analysis.py \
        --tickers MSFT CVX AMZN JPM KO --market SPY \
        --start 2019-01-01 --end 2024-01-01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / deterministic figure rendering
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from equity_statistics import (  # noqa: E402
    beta,
    correlation_matrix,
    covariance_matrix,
    efficient_frontier,
    fetch_prices,
    max_sharpe_portfolio,
    min_variance_portfolio,
    one_sample_ttest,
    quarterly_confidence_intervals,
    rolling_beta,
    sharpe_ratio,
    summary_stats,
    to_returns,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

DEFAULT_TICKERS = ["MSFT", "CVX", "AMZN", "JPM", "KO"]
DEFAULT_MARKET = "SPY"
DEFAULT_START = "2019-01-01"
DEFAULT_END = "2024-01-01"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed ``tickers``, ``market``, ``start``, ``end``, ``risk_free``,
        ``rolling_window`` and ``alpha`` options.
    """
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS, help="Asset tickers.")
    p.add_argument("--market", default=DEFAULT_MARKET, help="Market-proxy ticker.")
    p.add_argument("--start", default=DEFAULT_START, help="Start date (YYYY-MM-DD).")
    p.add_argument("--end", default=DEFAULT_END, help="End date (YYYY-MM-DD, exclusive).")
    p.add_argument("--risk-free", type=float, default=0.04, help="Annual risk-free rate.")
    p.add_argument("--rolling-window", type=int, default=60, help="Rolling-beta window (days).")
    p.add_argument("--alpha", type=float, default=0.05, help="Significance level for tests.")
    return p.parse_args()


def main() -> None:
    """Run the full study and write figures to ``examples/outputs/``."""
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_tickers = [*args.tickers, args.market]
    print(f"Fetching {all_tickers} over [{args.start}, {args.end}) ...")
    prices = fetch_prices(all_tickers, start=args.start, end=args.end)
    returns = to_returns(prices, kind="simple")
    log_returns = to_returns(prices, kind="log")
    market_col = args.market.upper()
    asset_cols = [t.upper() for t in args.tickers]

    pd.set_option("display.float_format", lambda v: f"{v: .6f}")

    # 1. EDA -----------------------------------------------------------------
    print("\n=== Summary statistics (daily simple returns) ===")
    stats_table = summary_stats(returns)
    print(stats_table.to_string())

    print("\n=== Annualized correlation matrix ===")
    print(correlation_matrix(returns).to_string())

    ann_cov = covariance_matrix(returns, annualized=True)

    # 2. Interval estimation -------------------------------------------------
    focus = asset_cols[0]
    print(f"\n=== Quarterly 95% t-confidence intervals for {focus} (mean daily return) ===")
    qci = quarterly_confidence_intervals(returns[focus], confidence=0.95)
    print(qci.head(8).to_string())
    for conf in (0.90, 0.95, 0.99):
        last = quarterly_confidence_intervals(returns[focus], confidence=conf).iloc[-1]
        print(
            f"  Most recent quarter at {int(conf * 100)}%: "
            f"mean={last['mean']:.5f}  CI=({last['lower']:.5f}, {last['upper']:.5f})  "
            f"n={int(last['n'])}  df={int(last['df'])}"
        )

    # 3. CAPM beta -----------------------------------------------------------
    print(f"\n=== CAPM beta vs {market_col} (full sample, 95% CI) ===")
    betas = {}
    for col in asset_cols:
        est = beta(returns[col], returns[market_col], confidence=0.95)
        betas[col] = est
        print(
            f"  {col:5s} beta={est.beta:6.3f}  CI=({est.lower:.3f}, {est.upper:.3f})  "
            f"R^2={est.r_squared:.3f}  ({est.interpretation()})"
        )

    # 4. Hypothesis testing --------------------------------------------------
    print(f"\n=== One-sided t-test: H0 mean daily return <= 0 (alpha={args.alpha}) ===")
    for col in asset_cols:
        res = one_sample_ttest(
            returns[col], mu_0=0.0, alternative="greater", alpha=args.alpha
        )
        print(
            f"  {col:5s} t={res.statistic:6.3f}  p={res.p_value:.4f}  "
            f"df={res.df:.0f}  -> {res.decision()}"
        )

    # 5. Portfolio extension -------------------------------------------------
    print(f"\n=== Annualized Sharpe ratios (rf={args.risk_free:.2%}) ===")
    for col in asset_cols:
        sr = sharpe_ratio(returns[col], risk_free_rate=args.risk_free)
        print(f"  {col:5s} Sharpe={sr:6.3f}")

    ann_returns = stats_table.loc[asset_cols, "ann_return"]
    asset_cov = ann_cov.loc[asset_cols, asset_cols]

    mvp = min_variance_portfolio(ann_returns, asset_cov, risk_free_rate=args.risk_free)
    msr = max_sharpe_portfolio(ann_returns, asset_cov, risk_free_rate=args.risk_free)
    print("\n=== Global minimum-variance portfolio (long-only) ===")
    print(f"  return={mvp.expected_return:.4f}  vol={mvp.volatility:.4f}  sharpe={mvp.sharpe:.3f}")
    print("  weights: " + ", ".join(f"{k}={v:.3f}" for k, v in mvp.weights.items()))
    print("\n=== Maximum-Sharpe (tangency) portfolio (long-only) ===")
    print(f"  return={msr.expected_return:.4f}  vol={msr.volatility:.4f}  sharpe={msr.sharpe:.3f}")
    print("  weights: " + ", ".join(f"{k}={v:.3f}" for k, v in msr.weights.items()))

    frontier = efficient_frontier(ann_returns, asset_cov, n_points=60, long_only=True)

    # Figures ----------------------------------------------------------------
    _plot_return_distributions(log_returns[asset_cols])
    _plot_rolling_beta(returns, asset_cols, market_col, args.rolling_window)
    _plot_efficient_frontier(frontier, mvp, msr, ann_returns, asset_cov)
    print(f"\nFigures written to {OUTPUT_DIR}")


def _plot_return_distributions(log_returns: pd.DataFrame) -> None:
    """Plot per-asset daily log-return histograms with a normal overlay.

    Parameters
    ----------
    log_returns : pandas.DataFrame
        Daily log returns (dates x tickers).
    """
    cols = list(log_returns.columns)
    n = len(cols)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    for i, col in enumerate(cols):
        ax = axes[i // ncol][i % ncol]
        series = log_returns[col].dropna()
        ax.hist(series, bins=60, density=True, alpha=0.7, color="steelblue")
        mu, sigma = series.mean(), series.std(ddof=1)
        grid = np.linspace(series.min(), series.max(), 200)
        normal = np.exp(-0.5 * ((grid - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
        ax.plot(grid, normal, "r-", lw=1.2, label="normal fit")
        ax.set_title(f"{col} daily log returns")
        ax.legend(fontsize=8)
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "return_distributions.png", dpi=130)
    plt.close(fig)


def _plot_rolling_beta(
    returns: pd.DataFrame, asset_cols: list[str], market_col: str, window: int
) -> None:
    """Plot rolling CAPM beta for each asset against the market.

    Parameters
    ----------
    returns : pandas.DataFrame
        Daily simple returns.
    asset_cols : list of str
        Asset columns to plot.
    market_col : str
        Market-proxy column.
    window : int
        Rolling-window length in trading days.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    for col in asset_cols:
        rb = rolling_beta(returns[col], returns[market_col], window=window)
        ax.plot(rb.index, rb["beta"], label=col, lw=1.1)
    ax.axhline(1.0, color="gray", ls="--", lw=0.8, label="market beta = 1")
    ax.set_title(f"{window}-day rolling CAPM beta vs {market_col}")
    ax.set_ylabel("beta")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "rolling_beta.png", dpi=130)
    plt.close(fig)


def _plot_efficient_frontier(
    frontier: pd.DataFrame,
    mvp,  # noqa: ANN001 - Portfolio
    msr,  # noqa: ANN001 - Portfolio
    ann_returns: pd.Series,
    ann_cov: pd.DataFrame,
) -> None:
    """Plot the efficient frontier with the key portfolios and single assets.

    Parameters
    ----------
    frontier : pandas.DataFrame
        Output of :func:`equity_statistics.efficient_frontier`.
    mvp, msr : equity_statistics.Portfolio
        Minimum-variance and maximum-Sharpe portfolios.
    ann_returns : pandas.Series
        Annualized expected returns per asset.
    ann_cov : pandas.DataFrame
        Annualized covariance matrix.
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    if not frontier.empty:
        # Split at the minimum-variance return: the efficient branch lies above
        # it (solid), the inefficient lower branch below it (dashed).
        mvp_return = mvp.expected_return
        upper = frontier[frontier["target_return"] >= mvp_return]
        lower = frontier[frontier["target_return"] <= mvp_return]
        ax.plot(lower["volatility"], lower["target_return"], "b--", lw=1.0, alpha=0.5)
        ax.plot(
            upper["volatility"],
            upper["target_return"],
            "b-",
            lw=1.5,
            label="efficient frontier",
        )
    asset_vol = np.sqrt(np.diag(ann_cov.to_numpy()))
    ax.scatter(asset_vol, ann_returns.to_numpy(), c="gray", marker="o", s=40, label="single assets")
    for name, vol, ret in zip(ann_returns.index, asset_vol, ann_returns.to_numpy(), strict=True):
        ax.annotate(name, (vol, ret), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.scatter(
        [mvp.volatility], [mvp.expected_return], c="green", marker="*", s=220, label="min variance"
    )
    ax.scatter(
        [msr.volatility], [msr.expected_return], c="red", marker="*", s=220, label="max Sharpe"
    )
    ax.set_xlabel("annualized volatility")
    ax.set_ylabel("annualized expected return")
    ax.set_title("Markowitz efficient frontier (long-only)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "efficient_frontier.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()

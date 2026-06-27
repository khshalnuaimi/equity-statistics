"""equity-statistics: a reproducible statistical analysis toolkit for equity returns.

The package bundles four classical analyses plus a portfolio extension over
public market data fetched from Yahoo Finance:

* :mod:`~equity_statistics.data` -- fetch/cache prices, compute simple and log
  returns;
* :mod:`~equity_statistics.eda` -- summary statistics, annualized covariance and
  correlation;
* :mod:`~equity_statistics.intervals` -- quarterly aggregation and Student-t
  confidence intervals for mean returns;
* :mod:`~equity_statistics.capm` -- CAPM beta (full-sample and rolling) on
  returns, with confidence intervals;
* :mod:`~equity_statistics.hypothesis` -- one- and two-sample t-tests on mean
  returns;
* :mod:`~equity_statistics.portfolio` -- Sharpe ratios and the Markowitz
  efficient frontier.

Educational use only; nothing here is investment advice.
"""

from __future__ import annotations

from .capm import BetaEstimate, beta, rolling_beta
from .data import fetch_prices, to_returns
from .eda import correlation_matrix, covariance_matrix, summary_stats
from .hypothesis import TTestResult, one_sample_ttest, two_sample_ttest
from .intervals import (
    ConfidenceInterval,
    quarterly_aggregate,
    quarterly_confidence_intervals,
    t_confidence_interval,
)
from .metrics import (
    TRADING_DAYS,
    annualize_covariance_matrix,
    annualize_return,
    annualize_volatility,
)
from .portfolio import (
    Portfolio,
    efficient_frontier,
    max_sharpe_portfolio,
    min_variance_portfolio,
    sharpe_ratio,
)

__version__ = "0.1.0"

__all__ = [
    # data
    "fetch_prices",
    "to_returns",
    # eda
    "summary_stats",
    "covariance_matrix",
    "correlation_matrix",
    # intervals
    "ConfidenceInterval",
    "t_confidence_interval",
    "quarterly_aggregate",
    "quarterly_confidence_intervals",
    # capm
    "BetaEstimate",
    "beta",
    "rolling_beta",
    # hypothesis
    "TTestResult",
    "one_sample_ttest",
    "two_sample_ttest",
    # portfolio
    "Portfolio",
    "sharpe_ratio",
    "min_variance_portfolio",
    "max_sharpe_portfolio",
    "efficient_frontier",
    # metrics
    "TRADING_DAYS",
    "annualize_return",
    "annualize_volatility",
    "annualize_covariance_matrix",
    "__version__",
]

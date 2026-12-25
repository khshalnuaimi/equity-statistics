# equity-statistics

A reproducible statistical analysis of equity returns: exploratory analysis, confidence-interval estimation, CAPM beta, and hypothesis testing, on public market data.

[![Tests](https://github.com/khshalnuaimi/equity-statistics/actions/workflows/tests.yml/badge.svg)](https://github.com/khshalnuaimi/equity-statistics/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

## Overview

This toolkit takes a basket of stocks and a market index, computes daily returns, and runs four classical statistical analyses plus a portfolio extension. It is built to be read, re-run, and trusted: every figure comes from public data that anyone can re-fetch, the math is unit-tested against hand calculations and `scipy`, and the code is typed and documented.

The four core analyses answer questions a return series naturally raises:

- **What do the returns look like?** Exploratory analysis describes the marginal distributions (mean, volatility, skew, fat tails) and the joint structure (covariance, correlation).
- **How precisely do we know the mean?** Interval estimation puts Student-t confidence intervals around quarterly mean returns, with the correct standard error and degrees of freedom.
- **How does each stock move with the market?** CAPM beta measures systematic risk as the slope of stock returns on market returns, with a confidence interval and a rolling view through time.
- **Is the average return significantly positive?** Hypothesis testing runs one- and two-sided t-tests on mean returns and reports the statistic, p-value, and decision.

The **portfolio extension** computes annualized Sharpe ratios for each asset and traces a Markowitz efficient frontier (global minimum-variance and maximum-Sharpe tangency portfolios), using the same return panel for a small mean-variance optimization.

## Methods

**Exploratory analysis.** Daily simple returns `P_t / P_{t-1} - 1` and log returns `ln(P_t) - ln(P_{t-1})` are computed with no forward-fill, so a price gap becomes a `NaN` return rather than a fabricated flat day. Summary statistics use the sample standard deviation (`ddof=1`); covariance is annualized linearly (`x 252`) and volatility by root-time (`x sqrt(252)`); correlation is scale-free.

**Confidence intervals (Student-t).** For a mean estimated from `n` observations with sample standard deviation `s`, the two-sided interval at confidence `1 - alpha` is

```
mu_hat  +/-  t_{alpha/2, df} * s / sqrt(n),     df = n - 1
```

where `s / sqrt(n)` is the standard error of the mean and `t_{alpha/2, df}` is the upper-`alpha/2` Student-t critical value. The t-distribution (not the normal) is used because the population variance is unknown and estimated from the same sample. Returns are aggregated by calendar quarter, and an interval can be computed for each quarter at any confidence level. The study prints 95% intervals for the first ticker's first eight quarters and 90%, 95% and 99% intervals for its most recent quarter.

**CAPM beta on returns.** Under the market model `r_i = alpha + beta * r_m + epsilon`, beta is

```
beta = Cov(r_i, r_m) / Var(r_m)
```

computed on **returns**, never on price levels — regressing prices on prices would capture shared trend and unit-root behaviour, not co-movement of period-to-period changes. The confidence interval uses the ordinary-least-squares slope standard error with `df = n - 2`: `beta +/- t_{alpha/2, n-2} * se(beta)`. Beta above 1 is aggressive, below 1 is defensive, near 1 tracks the market. A rolling-window version shows how beta drifts over time.

**Hypothesis testing.** One-sample t-tests check a single asset's mean return against a hypothesized value (e.g. `H0: mean daily return <= 0` against `H1: > 0`). Two-sample t-tests compare two assets' means, defaulting to Welch's correction for unequal variances. Statistics and p-values come from `scipy.stats`, with the directional adjustment applied for one-sided alternatives; `H0` is rejected when the p-value falls below the chosen significance level `alpha`.

**Sharpe ratio and efficient frontier.** The annualized Sharpe ratio is `(annualized mean - r_f) / annualized volatility`. The Markowitz frontier (Markowitz, 1952) minimizes portfolio variance `w' Sigma w` subject to a budget constraint and, optionally, long-only weights. The toolkit returns the global minimum-variance portfolio (closed-form when shorting is allowed, otherwise solved with `scipy.optimize`), the maximum-Sharpe tangency portfolio, and the full frontier traced by sweeping target returns. All portfolio inputs are annualized.

## Install

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# core library only
uv sync

# with data fetching (yfinance) and plotting (matplotlib)
uv sync --extra data --extra viz

# include the dev tools (pytest, ruff, mypy)
uv sync --extra data --extra viz --group dev
```

## Quickstart

```python
from equity_statistics import (
    fetch_prices, to_returns, summary_stats,
    beta, one_sample_ttest, sharpe_ratio, max_sharpe_portfolio, covariance_matrix,
)

prices = fetch_prices(["MSFT", "JPM", "KO", "SPY"], start="2019-01-01", end="2024-01-01")
returns = to_returns(prices, kind="simple")

print(summary_stats(returns))                         # EDA: per-asset moments
b = beta(returns["MSFT"], returns["SPY"])             # CAPM beta on returns
print(b.beta, b.lower, b.upper, b.interpretation())
t = one_sample_ttest(returns["MSFT"], 0.0, alternative="greater")  # mean > 0?
print(t.statistic, t.p_value, t.decision())
print(sharpe_ratio(returns["MSFT"], risk_free_rate=0.04))          # annualized Sharpe

ann_ret = summary_stats(returns).loc[["MSFT", "JPM", "KO"], "ann_return"]
ann_cov = covariance_matrix(returns).loc[["MSFT", "JPM", "KO"], ["MSFT", "JPM", "KO"]]
print(max_sharpe_portfolio(ann_ret, ann_cov, risk_free_rate=0.04).weights)
```

## The study

`examples/run_analysis.py` runs the complete pipeline as a command-line study. By default it fetches a five-stock basket spanning sectors — **MSFT** (technology), **CVX** (energy), **AMZN** (consumer/tech), **JPM** (financials), **KO** (consumer staples) — plus **SPY** as the market proxy, over **2019-01-01 to 2024-01-01**, from public Yahoo Finance data via `yfinance`. It prints the summary-statistics, correlation, quarterly-CI, beta, hypothesis-test, and portfolio tables, then writes three figures to `examples/outputs/`.

```bash
uv run --extra data --extra viz python examples/run_analysis.py

# or customize
uv run --extra data --extra viz python examples/run_analysis.py \
    --tickers MSFT CVX AMZN JPM KO --market SPY \
    --start 2019-01-01 --end 2024-01-01 --risk-free 0.04
```

Data is cached under `data/cache/` (git-ignored) keyed by tickers, dates, and price field, so re-runs are offline and reproducible.

## Results

The numbers below are the actual output of `examples/run_analysis.py` on its
default configuration: tickers **MSFT, CVX, AMZN, JPM, KO** with **SPY** as the
market proxy, over **2019-01-02 to 2023-12-29** (the realized trading-day span
of the requested `2019-01-01`–`2024-01-01` window), risk-free rate `4%`,
auto-adjusted daily closes from Yahoo Finance. Each series has **n = 1257**
daily simple returns. Numbers depend on the chosen window and will drift as
Yahoo back-adjusts history; re-run the study to regenerate them.

**Summary statistics (daily simple returns).** Mean returns are tiny and
positive; every series shows positive excess kurtosis (fat tails) — strongest
in CVX (21.9) and JPM (13.2).

| Asset | n | mean | std | skew | excess kurtosis | ann. return | ann. volatility |
|-------|----:|---------:|--------:|--------:|----------------:|------------:|----------------:|
| MSFT  | 1257 | 0.001271 | 0.019207 | -0.0041 |  7.05 | 0.3203 | 0.3049 |
| CVX   | 1257 | 0.000664 | 0.022352 | -0.2597 | 21.87 | 0.1674 | 0.3548 |
| AMZN  | 1257 | 0.000787 | 0.022187 |  0.0899 |  4.23 | 0.1984 | 0.3522 |
| JPM   | 1257 | 0.000750 | 0.020094 |  0.3960 | 13.20 | 0.1890 | 0.3190 |
| KO    | 1257 | 0.000397 | 0.013477 | -0.7346 |  8.80 | 0.1000 | 0.2139 |
| SPY   | 1257 | 0.000664 | 0.013226 | -0.5522 | 11.50 | 0.1672 | 0.2100 |

**CAPM beta vs SPY (full sample, 95% CI).** Four of the five point estimates are
above 1, but the 95% interval for CVX includes 1. The consumer staple KO is
defensive. The interpretation column labels only the point estimate.

| Asset | beta | 95% CI | R² | interpretation |
|-------|-----:|:------:|----:|:--------------|
| MSFT | 1.197 | (1.152, 1.243) | 0.680 | aggressive |
| CVX  | 1.029 | (0.955, 1.103) | 0.371 | aggressive |
| AMZN | 1.088 | (1.017, 1.159) | 0.421 | aggressive |
| JPM  | 1.112 | (1.055, 1.170) | 0.536 | aggressive |
| KO   | 0.657 | (0.614, 0.700) | 0.416 | defensive  |

**Hypothesis test — one-sided `H0: mean daily return <= 0` vs `H1: > 0`
(alpha = 0.05, df = 1256).** Only MSFT clears the bar; the rest fail to reject
even though their sample means are positive — the daily signal-to-noise is too
low over this window.

| Asset | t | p-value | decision |
|-------|-----:|--------:|:---------|
| MSFT | 2.346 | 0.0096 | reject H0 |
| CVX  | 1.054 | 0.1461 | fail to reject |
| AMZN | 1.258 | 0.1043 | fail to reject |
| JPM  | 1.323 | 0.0930 | fail to reject |
| KO   | 1.044 | 0.1484 | fail to reject |

**Annualized Sharpe ratios (rf = 4%).** MSFT 0.919 · JPM 0.467 · AMZN 0.450 ·
CVX 0.359 · KO 0.280.

**Quarterly t-confidence interval (MSFT, most recent quarter, n = 63, df = 62).**
The interval widens with confidence and crosses zero at 95% and 99% but not at
90%: mean = 0.00289; 90% CI = (0.00018, 0.00560); 95% CI = (-0.00035, 0.00614);
99% CI = (-0.00142, 0.00721).

**Markowitz portfolios (long-only, annualized, rf = 4%).**

| Portfolio | return | volatility | Sharpe | weights |
|-----------|-------:|-----------:|-------:|:--------|
| Global minimum-variance | 0.1287 | 0.1985 | 0.447 | KO 0.706, AMZN 0.183, CVX 0.079, MSFT 0.020, JPM 0.012 |
| Maximum-Sharpe (tangency) | 0.3114 | 0.2946 | 0.921 | MSFT 0.932, JPM 0.066, CVX 0.002, AMZN 0.000, KO 0.000 |

The minimum-variance portfolio leans on the low-volatility staple (KO); the
tangency portfolio concentrates in the highest-Sharpe name (MSFT). Both
weight vectors sum to 1 and respect the long-only constraint.

![Daily log-return distributions per asset](docs/assets/return_distributions.png)
*Daily log-return distributions per asset with a fitted normal density, showing the characteristic fat tails of equity returns.*

![Rolling 60-day CAPM beta](docs/assets/rolling_beta.png)
*Rolling 60-day CAPM beta versus the market proxy, showing how each stock's systematic risk drifts through time.*

![Markowitz efficient frontier (long-only)](docs/assets/efficient_frontier.png)
*Markowitz efficient frontier (long-only) with the single assets, the global minimum-variance portfolio, and the maximum-Sharpe tangency portfolio marked.*

## References

- W. F. Sharpe (1964). "Capital Asset Prices: A Theory of Market Equilibrium under Conditions of Risk." *Journal of Finance*, 19(3), 425–442.
- J. Lintner (1965). "The Valuation of Risk Assets and the Selection of Risky Investments in Stock Portfolios and Capital Budgets." *Review of Economics and Statistics*, 47(1), 13–37.
- H. Markowitz (1952). "Portfolio Selection." *Journal of Finance*, 7(1), 77–91.
- W. F. Sharpe (1966). "Mutual Fund Performance." *Journal of Business*, 39(1), 119–138. (Sharpe ratio.)
- G. Casella and R. L. Berger (2002). *Statistical Inference*, 2nd ed. Duxbury. (t-distribution, confidence intervals, hypothesis testing.)

## Citation

If you use this work, please cite it (see `CITATION.cff`):

> Alnuaimi, K. (2026). *equity-statistics: A reproducible statistical analysis toolkit for equity returns* (Version 0.1.0) [Software]. https://github.com/khshalnuaimi/equity-statistics

## License

Released under the MIT License — see [`LICENSE`](LICENSE). Prices come from Yahoo Finance through yfinance and are not included in this repository. The MIT License covers only the code. Use of the data is subject to Yahoo's terms. yfinance is not affiliated with Yahoo.

This project is for education and research. It is **not investment advice**, and all results depend on the chosen tickers and date range.

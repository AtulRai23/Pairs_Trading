from itertools import combinations
import pandas as pd

from .statistics import correlation, cointegration_test, hedge_ratio, construct_spread, half_life


def correlation_candidates(prices, threshold=0.75):
    returns = prices.pct_change().dropna()
    corr = returns.corr()

    candidates = []
    for a, b in combinations(corr.columns, 2):
        value = float(corr.loc[a, b])
        if abs(value) >= threshold:
            candidates.append({
                "ticker_a": a,
                "ticker_b": b,
                "correlation": value,
            })

    return pd.DataFrame(candidates).sort_values(
        "correlation",
        key=lambda s: s.abs(),
        ascending=False,
    )


def analyze_pair(prices, ticker_a, ticker_b):
    pair = prices[[ticker_a, ticker_b]].dropna()
    x, y = pair[ticker_a], pair[ticker_b]

    corr = correlation(x.pct_change(), y.pct_change())
    coint = cointegration_test(x, y)
    hedge = hedge_ratio(x, y)
    spread = construct_spread(x, y, hedge["beta"], hedge["alpha"])

    return {
        "ticker_a": ticker_a,
        "ticker_b": ticker_b,
        "correlation": corr,
        "cointegration_pvalue": coint["pvalue"],
        "cointegrated": coint["cointegrated"],
        "beta": hedge["beta"],
        "alpha": hedge["alpha"],
        "r_squared": hedge["r_squared"],
        "half_life": half_life(spread),
    }


def scan_pairs(prices, correlation_threshold=0.75, pvalue_threshold=0.05):
    candidates = correlation_candidates(prices, correlation_threshold)
    results = []

    for row in candidates.itertuples(index=False):
        try:
            result = analyze_pair(prices, row.ticker_a, row.ticker_b)
            if result["cointegration_pvalue"] <= pvalue_threshold:
                results.append(result)
        except Exception:
            continue

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results).sort_values(
        ["cointegration_pvalue", "half_life"],
        ascending=[True, True],
    )

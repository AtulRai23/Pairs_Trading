import numpy as np
import pandas as pd


def log_prices(prices):
    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive")
    return np.log(prices)


def simple_returns(prices):
    return prices.pct_change().replace([np.inf, -np.inf], np.nan)


def log_returns(prices):
    return log_prices(prices).diff()


def rolling_beta(x, y, window=60):
    covariance = x.rolling(window).cov(y)
    variance = y.rolling(window).var()
    return covariance / variance.replace(0, np.nan)


def winsorize(series, lower=0.01, upper=0.99):
    lo, hi = series.quantile([lower, upper])
    return series.clip(lo, hi)


def prepare_pair(pair):
    result = pair.copy()
    result = result.replace([np.inf, -np.inf], np.nan).dropna()
    result = result[(result > 0).all(axis=1)]
    return result

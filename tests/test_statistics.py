import numpy as np
import pandas as pd

from src.statistics import correlation, hedge_ratio, construct_spread, adf_test


def test_correlation():
    x = pd.Series([1, 2, 3, 4, 5])
    y = pd.Series([2, 4, 6, 8, 10])
    assert correlation(x, y) > 0.99


def test_hedge_ratio():
    x = pd.Series([3, 5, 7, 9, 11], dtype=float)
    y = pd.Series([1, 2, 3, 4, 5], dtype=float)
    result = hedge_ratio(x, y)
    assert abs(result["beta"] - 2.0) < 0.1


def test_spread():
    x = pd.Series([3, 5, 7, 9], dtype=float)
    y = pd.Series([1, 2, 3, 4], dtype=float)
    spread = construct_spread(x, y, beta=2, alpha=1)
    assert np.allclose(spread.values, 0)


def test_adf_result_shape():
    rng = np.random.default_rng(42)
    series = pd.Series(np.cumsum(rng.normal(size=200)))
    result = adf_test(series)
    assert "pvalue" in result
    assert "stationary" in result

import numpy as np
import pandas as pd

from src.backtest import PairsBacktester
from src.performance import sharpe_ratio, max_drawdown


def test_backtest_has_equity():
    dates = pd.date_range("2024-01-01", periods=50)
    prices = pd.DataFrame({
        "A": 100 + np.arange(50),
        "B": 80 + np.arange(50) * 0.8,
    }, index=dates)
    position = pd.Series(1, index=dates)

    result = PairsBacktester(capital=100000).run(prices, position, beta=1.0)

    assert len(result) == 50
    assert "equity" in result.columns
    assert result["equity"].iloc[0] > 0


def test_sharpe_constant_returns():
    assert np.isnan(sharpe_ratio(pd.Series([0, 0, 0])))


def test_drawdown():
    equity = pd.Series([100, 110, 105, 120, 90])
    assert abs(max_drawdown(equity) - (90 / 120 - 1)) < 1e-10

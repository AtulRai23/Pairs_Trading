import numpy as np
import pandas as pd


class PairsBacktester:
    def __init__(
        self,
        transaction_cost=0.0005,
        capital=100000,
    ):
        self.transaction_cost = transaction_cost
        self.capital = capital

    def run(self, prices, position, beta):
        pair = prices.iloc[:, :2].copy()
        pair.columns = ["A", "B"]

        returns = pair.pct_change().fillna(0.0)

        # A position of +1 means long A / short beta units of B.
        # Normalize the two legs so the gross exposure is comparable.
        hedge = abs(beta)
        gross = 1.0 + hedge

        leg_a = returns["A"] / gross
        leg_b = -beta * returns["B"] / gross

        strategy_return = position.shift(1).fillna(0) * (leg_a + leg_b)

        turnover = position.diff().abs().fillna(position.abs())
        costs = turnover * self.transaction_cost

        net_return = strategy_return - costs
        equity = self.capital * (1.0 + net_return).cumprod()

        result = pd.DataFrame({
            "price_a": pair["A"],
            "price_b": pair["B"],
            "position": position,
            "gross_return": strategy_return,
            "cost": costs,
            "net_return": net_return,
            "equity": equity,
        })

        return result

    @staticmethod
    def trade_count(position):
        changes = position.diff().fillna(position)
        return int((changes != 0).sum())

    @staticmethod
    def daily_pnl(backtest):
        return backtest["net_return"] * backtest["equity"].shift(1).fillna(1.0)

from dataclasses import dataclass

from .signals import signal_frame
from .statistics import hedge_ratio, construct_spread
from .backtest import PairsBacktester
from .performance import summarize


@dataclass
class StrategyConfig:
    lookback: int = 60
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 3.5
    transaction_cost: float = 0.0005
    capital: float = 100000


class PairsTradingStrategy:
    def __init__(self, config=None):
        self.config = config or StrategyConfig()
        self.hedge = None

    def fit(self, pair_prices):
        x = pair_prices.iloc[:, 0]
        y = pair_prices.iloc[:, 1]
        self.hedge = hedge_ratio(x, y)
        return self

    def generate(self, pair_prices):
        if self.hedge is None:
            self.fit(pair_prices)

        spread = construct_spread(
            pair_prices.iloc[:, 0],
            pair_prices.iloc[:, 1],
            self.hedge["beta"],
            self.hedge["alpha"],
        )

        signals = signal_frame(
            spread,
            window=self.config.lookback,
            entry_z=self.config.entry_z,
            exit_z=self.config.exit_z,
            stop_z=self.config.stop_z,
        )
        return signals

    def backtest(self, pair_prices):
        signals = self.generate(pair_prices)

        engine = PairsBacktester(
            transaction_cost=self.config.transaction_cost,
            capital=self.config.capital,
        )

        result = engine.run(
            pair_prices,
            signals["position"],
            self.hedge["beta"],
        )

        return result, summarize(result)

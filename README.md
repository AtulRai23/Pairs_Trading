# Pairs Trading & Cointegration Strategy

A quantitative trading project that investigates market-neutral statistical arbitrage using pairs of related equities.

The project covers pair selection, correlation screening, Engle-Granger cointegration testing, hedge-ratio estimation, spread construction, z-score based entry/exit signals, transaction costs, position sizing, and historical backtesting.

## Project structure

```text
Pairs_Trading/
├── config.yaml
├── requirements.txt
├── README.md
├── data/
│   └── README.md
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── pair_selection.py
│   ├── statistics.py
│   ├── signals.py
│   ├── backtest.py
│   ├── performance.py
│   ├── strategy.py
│   ├── experiment.py
│   └── main.py
├── tests/
│   ├── test_statistics.py
│   ├── test_signals.py
│   └── test_backtest.py
└── docs/
    ├── STRATEGY.md
    └── STUDY_GUIDE.md
```

## Strategy

For two price series X and Y, the project estimates:

```text
X_t = alpha + beta * Y_t + epsilon_t
```

The residual `epsilon_t` is treated as the spread.

A rolling z-score measures how far the current spread is from its recent mean:

```text
z_t = (spread_t - rolling_mean_t) / rolling_std_t
```

The basic strategy opens a trade when the absolute z-score becomes sufficiently large and closes the trade when the spread mean-reverts.

## Pipeline

```text
Price Data
    |
    v
Cleaning / Alignment
    |
    v
Correlation Screening
    |
    v
Cointegration Testing
    |
    v
Hedge Ratio
    |
    v
Spread Construction
    |
    v
Rolling Z-Score
    |
    v
Trading Signals
    |
    v
Backtest
    |
    v
Performance Metrics
```

## Data

The implementation accepts CSV price files with:

```text
Date, Close
```

For example:

```text
data/AAPL.csv
data/MSFT.csv
```

The data loader also supports a directory containing multiple ticker files.

Historical market data should be obtained from a suitable market-data provider.

## Running

```bash
pip install -r requirements.txt
python -m src.main --data-dir data --ticker-a AAPL --ticker-b MSFT
```

Run pair scanning:

```bash
python -m src.main --data-dir data --scan
```

Run tests:

```bash
pytest -q
```

## Performance metrics

The backtester reports:

- cumulative return
- annualized return
- annualized volatility
- Sharpe ratio
- maximum drawdown
- number of trades
- win rate
- average trade return

Transaction costs can be configured to avoid evaluating a frictionless strategy only.

## Important assumptions

This is a historical research/backtesting implementation. Backtest results are not evidence that a strategy will produce the same performance in live markets.

The implementation is intended to demonstrate the mechanics of statistical arbitrage, not to provide investment advice.

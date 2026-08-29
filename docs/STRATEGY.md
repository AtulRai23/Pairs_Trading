# Strategy Notes

## 1. Correlation is only a screening step

Highly correlated assets are not necessarily cointegrated. Correlation measures co-movement of returns, while cointegration concerns whether a linear combination of non-stationary price series can be stationary.

The workflow therefore uses correlation to reduce the search space and an Engle-Granger cointegration test for further selection.

## 2. Hedge ratio

The hedge ratio is estimated through ordinary least squares:

```text
X = alpha + beta * Y + epsilon
```

The residual becomes the trading spread.

## 3. Z-score

A rolling mean and standard deviation are calculated on the spread. The z-score indicates whether the spread is unusually far from its recent level.

## 4. Position convention

```text
z <= -entry -> +1
z >= +entry -> -1
|z| <= exit -> 0
```

A positive position represents buying the first asset and shorting the hedge leg.

## 5. Backtesting

Signals are shifted by one day before returns are applied. This avoids using today's generated signal to capture today's close-to-close return.

Transaction costs are charged whenever the position changes.

## 6. Risk

Useful controls include:

- maximum spread z-score
- stop conditions
- position limits
- transaction costs
- volatility scaling
- maximum holding period
- walk-forward validation

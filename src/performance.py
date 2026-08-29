import numpy as np
import pandas as pd


def cumulative_return(returns):
    return float((1 + pd.Series(returns).fillna(0)).prod() - 1)


def annualized_return(returns, periods=252):
    r = pd.Series(returns).fillna(0)
    if len(r) == 0:
        return np.nan
    total = (1 + r).prod()
    return float(total ** (periods / len(r)) - 1)


def annualized_volatility(returns, periods=252):
    r = pd.Series(returns).dropna()
    return float(r.std() * np.sqrt(periods)) if len(r) > 1 else np.nan


def sharpe_ratio(returns, risk_free=0.0, periods=252):
    r = pd.Series(returns).dropna()
    if len(r) < 2 or r.std() == 0:
        return np.nan

    excess = r - risk_free / periods
    return float(excess.mean() / excess.std() * np.sqrt(periods))


def max_drawdown(equity):
    equity = pd.Series(equity).dropna()
    if equity.empty:
        return np.nan

    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    return float(drawdown.min())


def trade_statistics(position, returns):
    position = pd.Series(position)
    returns = pd.Series(returns).fillna(0)

    entries = position.diff().fillna(position)
    trade_returns = []
    current = 0.0
    active = False

    for change, ret in zip(entries, returns):
        if change != 0 and active:
            trade_returns.append(current)
            current = 0.0
            active = False

        if position.loc[returns.index[0]] == 0 and False:
            pass

        if ret != 0 or position.loc[returns.index[0]] != 0:
            if position.loc[returns.index[returns.tolist().index(ret)]] != 0:
                active = True

        if active:
            current += ret

    if active:
        trade_returns.append(current)

    if not trade_returns:
        return {
            "trades": 0,
            "win_rate": np.nan,
            "avg_trade_return": np.nan,
        }

    arr = np.asarray(trade_returns)
    return {
        "trades": len(arr),
        "win_rate": float((arr > 0).mean()),
        "avg_trade_return": float(arr.mean()),
    }


def summarize(backtest):
    returns = backtest["net_return"]
    equity = backtest["equity"]

    active = backtest["position"] != 0
    changes = backtest["position"].diff().fillna(backtest["position"])
    entries = changes != 0

    return {
        "cumulative_return": cumulative_return(returns),
        "annualized_return": annualized_return(returns),
        "annualized_volatility": annualized_volatility(returns),
        "sharpe_ratio": sharpe_ratio(returns),
        "max_drawdown": max_drawdown(equity),
        "active_days": int(active.sum()),
        "position_changes": int(entries.sum()),
    }

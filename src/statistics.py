import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


def correlation(x, y):
    aligned = pd.concat([x, y], axis=1).dropna()
    return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))


def hedge_ratio(x, y):
    aligned = pd.concat([x, y], axis=1).dropna()
    X = sm.add_constant(aligned.iloc[:, 1].values)
    model = sm.OLS(aligned.iloc[:, 0].values, X).fit()

    return {
        "alpha": float(model.params[0]),
        "beta": float(model.params[1]),
        "r_squared": float(model.rsquared),
    }


def construct_spread(x, y, beta=None, alpha=None):
    aligned = pd.concat([x, y], axis=1).dropna()
    if beta is None:
        params = hedge_ratio(aligned.iloc[:, 0], aligned.iloc[:, 1])
        beta = params["beta"]
        alpha = params["alpha"]

    spread = aligned.iloc[:, 0] - beta * aligned.iloc[:, 1]
    if alpha is not None:
        spread = spread - alpha

    spread.name = "spread"
    return spread


def adf_test(series):
    clean = pd.Series(series).dropna()
    statistic, pvalue, used_lag, observations, critical, _ = adfuller(clean)

    return {
        "statistic": float(statistic),
        "pvalue": float(pvalue),
        "used_lag": int(used_lag),
        "observations": int(observations),
        "critical_values": critical,
        "stationary": bool(pvalue < 0.05),
    }


def cointegration_test(x, y):
    aligned = pd.concat([x, y], axis=1).dropna()
    statistic, pvalue, critical = coint(
        aligned.iloc[:, 0],
        aligned.iloc[:, 1],
    )

    return {
        "statistic": float(statistic),
        "pvalue": float(pvalue),
        "critical_values": critical,
        "cointegrated": bool(pvalue < 0.05),
    }


def half_life(spread):
    series = pd.Series(spread).dropna()
    lagged = series.shift(1)
    delta = series.diff()

    regression = pd.concat([delta, lagged], axis=1).dropna()
    if regression.empty:
        return np.nan

    X = sm.add_constant(regression.iloc[:, 1].values)
    model = sm.OLS(regression.iloc[:, 0].values, X).fit()
    coefficient = model.params[1]

    if coefficient >= 0:
        return np.inf

    return float(-np.log(2) / coefficient)


def hurst_exponent(series):
    values = np.asarray(pd.Series(series).dropna(), dtype=float)
    if len(values) < 20:
        return np.nan

    lags = range(2, min(100, len(values) // 2))
    tau = []

    for lag in lags:
        differences = values[lag:] - values[:-lag]
        tau.append(np.sqrt(np.std(differences)))

    slope = np.polyfit(np.log(list(lags)), np.log(tau), 1)[0]
    return float(slope * 2)

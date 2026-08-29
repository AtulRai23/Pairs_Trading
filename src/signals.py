import numpy as np
import pandas as pd


def rolling_zscore(spread, window=60):
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    z = (spread - mean) / std.replace(0, np.nan)
    z.name = "zscore"
    return z


def generate_positions(
    zscore,
    entry_z=2.0,
    exit_z=0.5,
    stop_z=3.5,
):
    position = 0
    positions = []

    for value in zscore:
        if not np.isfinite(value):
            positions.append(0)
            continue

        if position == 0:
            if value <= -entry_z:
                position = 1
            elif value >= entry_z:
                position = -1

        elif position == 1:
            if value >= -exit_z:
                position = 0
            elif value <= -stop_z:
                position = 0

        elif position == -1:
            if value <= exit_z:
                position = 0
            elif value >= stop_z:
                position = 0

        positions.append(position)

    return pd.Series(positions, index=zscore.index, name="position")


def signal_frame(spread, window=60, entry_z=2.0, exit_z=0.5, stop_z=3.5):
    z = rolling_zscore(spread, window)
    position = generate_positions(z, entry_z, exit_z, stop_z)

    return pd.DataFrame({
        "spread": spread,
        "zscore": z,
        "position": position,
    })


def position_changes(position):
    changes = position.diff().fillna(position)
    return changes


def trade_entries(position):
    changes = position_changes(position)
    return changes[changes != 0]

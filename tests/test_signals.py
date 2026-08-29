import pandas as pd

from src.signals import rolling_zscore, generate_positions, signal_frame


def test_zscore_index():
    spread = pd.Series(range(100), dtype=float)
    z = rolling_zscore(spread, window=20)
    assert len(z) == len(spread)
    assert z.index.equals(spread.index)


def test_entry_and_exit():
    z = pd.Series([0, 0, -2.5, -2.6, -0.2, 0.0, 2.4, 0.2])
    positions = generate_positions(z, entry_z=2, exit_z=0.5)
    assert positions.iloc[2] == 1
    assert positions.iloc[4] == 0
    assert positions.iloc[6] == -1
    assert positions.iloc[7] == 0


def test_signal_frame():
    spread = pd.Series(range(100), dtype=float)
    result = signal_frame(spread, window=10)
    assert {"spread", "zscore", "position"} <= set(result.columns)

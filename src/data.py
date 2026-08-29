from pathlib import Path
import pandas as pd


def load_price_file(path):
    path = Path(path)
    frame = pd.read_csv(path)

    date_column = next(
        (c for c in frame.columns if c.lower() in {"date", "datetime", "timestamp"}),
        None,
    )
    if date_column is None:
        raise ValueError(f"{path} does not contain a date column")

    close_column = next(
        (c for c in frame.columns if c.lower() in {"close", "adj close", "adj_close"}),
        None,
    )
    if close_column is None:
        raise ValueError(f"{path} does not contain a Close column")

    result = frame[[date_column, close_column]].copy()
    result.columns = ["Date", "Close"]
    result["Date"] = pd.to_datetime(result["Date"])
    result["Close"] = pd.to_numeric(result["Close"], errors="coerce")
    result = result.dropna().drop_duplicates("Date")
    return result.sort_values("Date").set_index("Date")


def load_universe(data_dir):
    data_dir = Path(data_dir)
    prices = {}

    for path in sorted(data_dir.glob("*.csv")):
        ticker = path.stem.upper()
        try:
            prices[ticker] = load_price_file(path)["Close"].rename(ticker)
        except ValueError:
            continue

    if not prices:
        raise FileNotFoundError(f"No usable price CSV files found in {data_dir}")

    return pd.concat(prices.values(), axis=1).sort_index()


def align_pair(prices, ticker_a, ticker_b):
    if ticker_a not in prices or ticker_b not in prices:
        raise KeyError("Both tickers must be present in the price universe")

    pair = prices[[ticker_a, ticker_b]].dropna()
    if len(pair) < 30:
        raise ValueError("Not enough overlapping observations")

    return pair

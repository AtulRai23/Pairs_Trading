import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .data import load_universe, align_pair
from .pair_selection import scan_pairs, analyze_pair
from .strategy import PairsTradingStrategy, StrategyConfig


def run_pair(prices, ticker_a, ticker_b, config):
    pair = align_pair(prices, ticker_a, ticker_b)
    strategy = PairsTradingStrategy(config)
    result, metrics = strategy.backtest(pair)
    return result, metrics, strategy.hedge


def save_report(result, metrics, hedge, output_dir, name):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.Series(metrics).to_csv(output_dir / f"{name}_metrics.csv")
    result.to_csv(output_dir / f"{name}_backtest.csv")

    fig = plt.figure(figsize=(10, 6))
    result["equity"].plot()
    plt.title(f"{name} Equity Curve")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.tight_layout()
    fig.savefig(output_dir / f"{name}_equity.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 6))
    result["position"].plot(drawstyle="steps-post")
    plt.title(f"{name} Position")
    plt.xlabel("Date")
    plt.ylabel("Position")
    plt.tight_layout()
    fig.savefig(output_dir / f"{name}_position.png", dpi=150)
    plt.close(fig)

    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Pairs trading research pipeline")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--ticker-a")
    parser.add_argument("--ticker-b")
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    prices = load_universe(args.data_dir)

    if args.scan:
        result = scan_pairs(prices)
        print(result.to_string(index=False))
        return

    if not args.ticker_a or not args.ticker_b:
        parser.error("Provide --ticker-a and --ticker-b or use --scan")

    config = StrategyConfig()
    result, metrics, hedge = run_pair(
        prices,
        args.ticker_a.upper(),
        args.ticker_b.upper(),
        config,
    )

    save_report(
        result,
        metrics,
        hedge,
        args.output_dir,
        f"{args.ticker_a.upper()}_{args.ticker_b.upper()}",
    )

    print("Hedge ratio:", hedge)
    print("Performance:")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

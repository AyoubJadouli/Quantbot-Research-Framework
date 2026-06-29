from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_SYMBOLS = [
    "BNBUSDT",
    "BTCUSDT",
    "ETHUSDT",
    "MEGAUSDT",
    "REUSDT",
    "SOLUSDT",
    "TAOUSDT",
    "WLDUSDT",
    "XRPUSDT",
    "ZECUSDT",
]


def _load_candles(candle_dir: Path, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    path = candle_dir / f"{symbol}_5m.csv.gz"
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    return frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)].sort_values("timestamp")


def _nearest_price(candles: pd.DataFrame, timestamp: pd.Timestamp) -> float:
    idx = candles["timestamp"].searchsorted(timestamp)
    if idx <= 0:
        return float(candles.iloc[0]["close"])
    if idx >= len(candles):
        return float(candles.iloc[-1]["close"])
    before = candles.iloc[idx - 1]
    after = candles.iloc[idx]
    if abs(after["timestamp"] - timestamp) < abs(timestamp - before["timestamp"]):
        return float(after["close"])
    return float(before["close"])


def plot_trade_dots(
    *,
    trades_path: Path,
    candle_dir: Path,
    out: Path,
    fold: int,
    start: str,
    end: str,
    symbols: list[str],
) -> pd.DataFrame:
    trades = pd.read_csv(trades_path)
    trades["entry_timestamp"] = pd.to_datetime(trades["entry_timestamp"], utc=True)
    trades["exit_timestamp"] = pd.to_datetime(trades["exit_timestamp"], utc=True)
    plot_start = pd.Timestamp(start)
    plot_end = pd.Timestamp(end)
    plot_trades = trades[
        (trades["fold"].astype(int) == fold)
        & (trades["entry_timestamp"] >= plot_start)
        & (trades["entry_timestamp"] <= plot_end)
    ].copy()
    fig, axes = plt.subplots(5, 2, figsize=(18, 18), sharex=True)
    axes = axes.ravel()
    for ax, symbol in zip(axes, symbols):
        candles = _load_candles(candle_dir, symbol, plot_start, plot_end)
        ax.plot(candles["timestamp"], candles["close"], color="#263238", linewidth=0.9)
        symbol_trades = plot_trades[plot_trades["symbol"] == symbol].copy()
        if not symbol_trades.empty:
            entry_y = [_nearest_price(candles, ts) for ts in symbol_trades["entry_timestamp"]]
            exit_y = np.array([_nearest_price(candles, ts) for ts in symbol_trades["exit_timestamp"]])
            ax.scatter(
                symbol_trades["entry_timestamp"],
                entry_y,
                marker="^",
                s=44,
                color="#1565c0",
                label="buy",
                zorder=4,
            )
            wins = symbol_trades["net_bps"].astype(float) > 0.0
            ax.scatter(
                symbol_trades.loc[wins, "exit_timestamp"],
                exit_y[wins.to_numpy()],
                marker="v",
                s=52,
                color="#2e7d32",
                label="sell win",
                zorder=5,
            )
            ax.scatter(
                symbol_trades.loc[~wins, "exit_timestamp"],
                exit_y[(~wins).to_numpy()],
                marker="v",
                s=52,
                color="#c62828",
                label="sell loss",
                zorder=5,
            )
        ax.set_title(f"{symbol}  trades={len(symbol_trades)}")
        ax.grid(True, alpha=0.2)
        ax.tick_params(axis="x", rotation=20)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3)
    fig.suptitle(f"All4One accepted trades, fold {fold}: buy blue, win sell green, loss sell red", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return plot_trades


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--symbols", nargs="*", default=DEFAULT_SYMBOLS)
    args = parser.parse_args()

    plotted = plot_trade_dots(
        trades_path=args.trades,
        candle_dir=args.candle_dir,
        out=args.out,
        fold=args.fold,
        start=args.start,
        end=args.end,
        symbols=args.symbols,
    )
    print(args.out)
    if plotted.empty:
        print("no plotted trades")
    else:
        print(plotted.groupby("symbol")["net_bps"].agg(["count", "sum", "mean"]).to_string())


if __name__ == "__main__":
    main()

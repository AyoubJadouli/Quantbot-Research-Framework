#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.dates as mdates
import pandas as pd

from quantbot.data.public_archive import PublicArchiveLoadResult, load_spot_klines

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SYMBOL_ORDER = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "DOGEUSDT",
    "SHIBUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "TRXUSDT",
)

PAIR_COLORS = {
    "BTCUSDT": "#f59e0b",
    "ETHUSDT": "#6366f1",
    "SOLUSDT": "#a855f7",
    "XRPUSDT": "#0ea5e9",
    "BNBUSDT": "#eab308",
    "DOGEUSDT": "#f97316",
    "SHIBUSDT": "#ef4444",
    "ADAUSDT": "#2563eb",
    "AVAXUSDT": "#dc2626",
    "TRXUSDT": "#14b8a6",
}


class _OfflineNotFound:
    status_code = 404
    headers: dict[str, str] = {}

    def raise_for_status(self) -> None:
        return None


def _offline_not_found(*_args: object, **_kwargs: object) -> _OfflineNotFound:
    return _OfflineNotFound()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot one validation month of hierarchical-LSTM buy and sell inference dots."
    )
    parser.add_argument(
        "--trades",
        type=Path,
        default=Path(
            "labs/results/hierarchical-extrema-lstm-20260709/validation-trades.csv"
        ),
    )
    parser.add_argument("--month", default="2026-06")
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/raw/overwiner-15m-1m")
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/hierarchical-extrema-lstm-visuals-20260709"),
    )
    return parser


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _month_bounds(value: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(f"{value}-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    return start, end


def _load_local(
    symbol: str,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path,
) -> PublicArchiveLoadResult:
    result = load_spot_klines(
        symbol=symbol,
        interval="1m",
        start=start,
        end=end,
        cache_dir=cache_dir,
        max_retries=0,
        http_get=_offline_not_found,
    )
    expected = pd.date_range(start, end, freq="1min", inclusive="left")
    observed = pd.DatetimeIndex(result.candles["timestamp"])
    if result.missing_days or not observed.equals(expected):
        raise ValueError(f"{symbol} lacks a complete local grid for {start:%Y-%m}")
    return result


def _plot(
    *,
    trades: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    symbols: tuple[str, ...],
    month: str,
    side: str,
    output: Path,
) -> None:
    if side not in ("buy", "sell"):
        raise ValueError("side must be buy or sell")
    time_column = "entry_time" if side == "buy" else "exit_time"
    price_column = "entry_price" if side == "buy" else "exit_price"
    marker = "o" if side == "buy" else "v"
    marker_color = "#22c55e" if side == "buy" else "#ef4444"

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(
        len(symbols),
        1,
        figsize=(16, 3.1 * len(symbols) + 2.4),
        sharex=True,
        constrained_layout=False,
    )
    if len(symbols) == 1:
        axes = [axes]
    for axis, symbol in zip(axes, symbols, strict=True):
        frame = prices[symbol]
        baseline = float(frame["close"].iloc[0])
        sampled = (
            frame.set_index("timestamp")["close"]
            .resample("15min", label="right", closed="right")
            .last()
            .dropna()
        )
        normalized = 100.0 * sampled / baseline
        axis.plot(
            normalized.index,
            normalized.to_numpy(),
            color=PAIR_COLORS[symbol],
            linewidth=1.25,
            alpha=0.92,
            label=f"{symbol} 15m close",
        )
        selected = trades[trades["symbol"] == symbol].copy()
        selected_time = pd.to_datetime(selected[time_column], utc=True)
        selected_price = 100.0 * selected[price_column].astype(float) / baseline
        axis.scatter(
            selected_time,
            selected_price,
            s=78,
            marker=marker,
            color=marker_color,
            edgecolor="#111827",
            linewidth=0.9,
            zorder=5,
            label=f"Inferred {side} open",
        )
        for time, price in zip(selected_time, selected_price, strict=True):
            axis.annotate(
                str(time.day),
                (time, price),
                xytext=(0, 8 if side == "buy" else -13),
                textcoords="offset points",
                ha="center",
                va="bottom" if side == "buy" else "top",
                fontsize=7,
                color="#111827",
            )
        pnl = float(selected["net_bps_31"].sum())
        axis.set_title(
            f"{symbol} — {len(selected)} {side}s selected — "
            f"summed trade PnL {pnl:+.1f} bps at 31 bps",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        axis.axhline(100.0, color="#64748b", linewidth=0.7, linestyle="--", alpha=0.65)
        axis.set_ylabel("Index")
        axis.legend(loc="upper left", frameon=True, fontsize=8, ncols=2)
        axis.margins(x=0.005)

    day_locator = mdates.DayLocator(  # type: ignore[no-untyped-call]
        interval=5, tz=mdates.UTC
    )
    date_formatter = mdates.DateFormatter(  # type: ignore[no-untyped-call]
        "%b %d", tz=mdates.UTC
    )
    axes[-1].xaxis.set_major_locator(day_locator)
    axes[-1].xaxis.set_major_formatter(date_formatter)
    axes[-1].set_xlabel("UTC date")
    figure.suptitle(
        f"Hierarchical LSTM — {month} validation inferred {side.upper()} executions",
        fontsize=18,
        fontweight="bold",
        y=0.995,
    )
    figure.text(
        0.5,
        0.972,
        "Corrected frozen selector • exact one-minute execution opens • "
        "price lines are 15-minute closes normalized to 100",
        ha="center",
        fontsize=10,
        color="#334155",
    )
    figure.text(
        0.5,
        0.008,
        "Research-only visualization. Dots are scheduled causal model executions, "
        "not hindsight extrema; the displayed price index excludes fees.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    figure.tight_layout(rect=(0.025, 0.025, 0.995, 0.955), h_pad=1.5)
    figure.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _run(args: argparse.Namespace) -> int:
    start, end = _month_bounds(args.month)
    trades = pd.read_csv(args.trades)
    trade_date = pd.to_datetime(trades["date"], utc=True)
    trades = trades[(trade_date >= start) & (trade_date < end)].copy()
    if len(trades) != int((end - start) / pd.Timedelta(days=1)):
        raise ValueError("the selected month does not contain exactly one cycle per UTC day")
    symbols = tuple(
        symbol for symbol in SYMBOL_ORDER if symbol in set(trades["symbol"].astype(str))
    )
    prices: dict[str, pd.DataFrame] = {}
    sources: dict[str, list[dict[str, Any]]] = {}
    for symbol in symbols:
        result = _load_local(
            symbol, start=start, end=end, cache_dir=args.cache_dir
        )
        prices[symbol] = result.candles
        sources[symbol] = [asdict(item) for item in result.source_files]

    args.out.mkdir(parents=True, exist_ok=False)
    buy_path = args.out / f"{args.month}-buy-inference-dots.png"
    sell_path = args.out / f"{args.month}-sell-inference-dots.png"
    _plot(
        trades=trades,
        prices=prices,
        symbols=symbols,
        month=args.month,
        side="buy",
        output=buy_path,
    )
    _plot(
        trades=trades,
        prices=prices,
        symbols=symbols,
        month=args.month,
        side="sell",
        output=sell_path,
    )
    manifest = {
        "status": "RESEARCH_ONLY_NO_TRADE",
        "month": args.month,
        "source_trades": str(args.trades),
        "source_trades_sha256": _sha256_file(args.trades),
        "symbols": list(symbols),
        "cycles": len(trades),
        "buy_dots": len(trades),
        "sell_dots": len(trades),
        "source_files": sources,
        "plots": {
            buy_path.name: _sha256_file(buy_path),
            buy_path.with_suffix(".svg").name: _sha256_file(
                buy_path.with_suffix(".svg")
            ),
            sell_path.name: _sha256_file(sell_path),
            sell_path.with_suffix(".svg").name: _sha256_file(
                sell_path.with_suffix(".svg")
            ),
        },
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(buy_path)
    print(sell_path)
    return 0


def main() -> int:
    return _run(_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

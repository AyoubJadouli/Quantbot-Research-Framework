#!/usr/bin/env python3
"""Render a two-day zoom of the canonical January OverWiner oracle path."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "quantbot-matplotlib"),
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from generate_overwiner_oracle_pair_chart import (
    DEFAULT_DATASET,
    DEFAULT_ORACLE_ARTIFACT_MANIFEST,
    DEFAULT_PRICE_STORE,
    DEFAULT_TRADES,
    _load_canonical_inputs,
    _style_axis,
)
from matplotlib.lines import Line2D

VIEW_START = pd.Timestamp("2026-01-01T00:00:00Z")
VIEW_END = pd.Timestamp("2026-01-03T00:00:00Z")
DEFAULT_OUT = Path("labs/results/overwiner-perfect-win-pair-chart-2d-20260705")
CHART_NAME = "perfect-possibility-pair-close-buy-sell-2d.png"
MARKERS_NAME = "oracle-buy-sell-markers-2d.csv"
SUMMARY_NAME = "summary.json"
MANIFEST_NAME = "artifact-manifest.json"
EXPECTED_TRADE_COUNT = 265


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot the first two complete UTC days of the canonical January "
            "perfect-possibility oracle path."
        )
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--price-store", type=Path, default=DEFAULT_PRICE_STORE)
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument(
        "--oracle-artifact-manifest",
        type=Path,
        default=DEFAULT_ORACLE_ARTIFACT_MANIFEST,
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _two_day_slice(
    timestamps: pd.DatetimeIndex,
    close_prices: np.ndarray,
    trades: pd.DataFrame,
) -> tuple[pd.DatetimeIndex, np.ndarray, pd.DataFrame]:
    time_mask = (timestamps >= VIEW_START) & (timestamps <= VIEW_END)
    view_times = timestamps[time_mask]
    view_closes = close_prices[time_mask]
    entries = pd.to_datetime(trades["entry_time"], utc=True)
    exits = pd.to_datetime(trades["exit_time"], utc=True)
    trade_mask = (
        (entries >= VIEW_START)
        & (entries < VIEW_END)
        & (exits <= VIEW_END)
    )
    view_trades = trades.loc[trade_mask].copy()
    expected_rows = 2 * 24 * 60 + 1
    if len(view_times) != expected_rows:
        raise ValueError("two-day close slice must include 2,881 minute endpoints")
    if len(view_trades) != EXPECTED_TRADE_COUNT:
        raise ValueError("canonical two-day oracle trade count changed")
    return view_times, view_closes, view_trades


def _plot(
    output: Path,
    timestamps: pd.DatetimeIndex,
    close_prices: np.ndarray,
    trades: pd.DataFrame,
    symbols: tuple[str, ...],
) -> None:
    figure, axes_grid = plt.subplots(5, 2, figsize=(24, 22), sharex=True)
    figure.patch.set_facecolor("#F8FAFC")
    axes = tuple(axes_grid.flat)
    for pair_id, (symbol, axis) in enumerate(zip(symbols, axes, strict=True)):
        _style_axis(axis)
        axis.plot(
            timestamps,
            close_prices[:, pair_id],
            color="#334155",
            linewidth=0.95,
            alpha=0.95,
            zorder=1,
        )
        selected = trades[trades["symbol_id"] == pair_id]
        axis.scatter(
            selected["entry_time"],
            selected["entry_open"],
            marker="^",
            s=42,
            color="#16A34A",
            edgecolors="#F0FDF4",
            linewidths=0.35,
            alpha=0.90,
            zorder=3,
        )
        axis.scatter(
            selected["exit_time"],
            selected["exit_close"],
            marker="v",
            s=42,
            color="#DC2626",
            edgecolors="#FEF2F2",
            linewidths=0.35,
            alpha=0.90,
            zorder=3,
        )
        axis.set_title(
            f"{symbol}  ·  {len(selected):,} oracle trades",
            loc="left",
            fontsize=12,
            fontweight="bold",
            color="#0F172A",
        )
        axis.set_ylabel("USDT price", color="#475569", fontsize=9)
        axis.xaxis.set_major_locator(
            mdates.HourLocator(interval=6)  # type: ignore[no-untyped-call]
        )
        axis.xaxis.set_major_formatter(
            mdates.DateFormatter("%b %d\n%H:%M")  # type: ignore[no-untyped-call]
        )
        axis.set_xlim(VIEW_START, VIEW_END)
    for axis in axes[-2:]:
        axis.set_xlabel("UTC", color="#475569", fontsize=10)

    legend = (
        Line2D([0], [0], color="#334155", linewidth=1.4, label="1-minute close"),
        Line2D(
            [0],
            [0],
            marker="^",
            linestyle="None",
            markerfacecolor="#16A34A",
            markeredgecolor="#16A34A",
            markersize=8,
            label="BUY · next-minute open",
        ),
        Line2D(
            [0],
            [0],
            marker="v",
            linestyle="None",
            markerfacecolor="#DC2626",
            markeredgecolor="#DC2626",
            markersize=8,
            label="SELL · selected future close",
        ),
    )
    figure.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.956),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    figure.suptitle(
        "Perfect-Possibility Oracle — Two-Day Pair Zoom",
        x=0.06,
        y=0.994,
        ha="left",
        fontsize=22,
        fontweight="bold",
        color="#0F172A",
    )
    figure.text(
        0.06,
        0.973,
        (
            "Jan 1–2, 2026 UTC · 265 trades from the canonical January hindsight path · "
            "21 bps round-trip cost already included"
        ),
        ha="left",
        fontsize=12,
        color="#475569",
    )
    figure.text(
        0.5,
        0.50,
        "FUTURE-AWARE ORACLE · UNATTAINABLE · NOT MODEL PERFORMANCE · NO_TRADE",
        ha="center",
        va="center",
        rotation=19,
        fontsize=25,
        fontweight="bold",
        color="#DC2626",
        alpha=0.105,
    )
    figure.text(
        0.5,
        0.012,
        (
            "Green BUY = next-minute open. Red SELL = future-selected close. "
            "The exact Jan 3 00:00 endpoint is included to close the final Jan 2 trade."
        ),
        ha="center",
        fontsize=10.5,
        color="#475569",
    )
    figure.subplots_adjust(
        left=0.06,
        right=0.985,
        top=0.935,
        bottom=0.055,
        hspace=0.31,
        wspace=0.16,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)


def generate(args: argparse.Namespace) -> dict[str, Any]:
    outputs = tuple(
        args.out / name
        for name in (CHART_NAME, MARKERS_NAME, SUMMARY_NAME, MANIFEST_NAME)
    )
    existing = [path for path in outputs if path.exists()]
    if existing and not bool(args.overwrite):
        raise FileExistsError(f"refusing to overwrite two-day output: {existing[0]}")
    args.out.mkdir(parents=True, exist_ok=True)
    loaded = _load_canonical_inputs(
        args.dataset,
        args.price_store,
        args.trades,
        args.oracle_artifact_manifest,
    )
    data = loaded.prepared
    timestamps, close_prices, trades = _two_day_slice(
        data.timestamps,
        data.close_prices,
        data.trades,
    )
    chart_path = args.out / CHART_NAME
    marker_path = args.out / MARKERS_NAME
    _plot(chart_path, timestamps, close_prices, trades, data.symbols)
    marker_columns = (
        "symbol",
        "entry_time",
        "entry_open",
        "exit_time",
        "exit_close",
        "holding_minutes",
        "net_bps",
    )
    trades.loc[:, marker_columns].to_csv(marker_path, index=False)
    counts = {
        symbol: int((trades["symbol"] == symbol).sum()) for symbol in data.symbols
    }
    summary: dict[str, Any] = {
        "status": "FUTURE_AWARE_ORACLE_TWO_DAY_VISUAL_ONLY",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "model_performance": False,
        "view_start": VIEW_START.isoformat(),
        "view_end_inclusive": VIEW_END.isoformat(),
        "duration_hours": 48,
        "close_rows_including_endpoint": len(timestamps),
        "trades": len(trades),
        "wins": int((trades["net_bps"] > 0.0).sum()),
        "trade_counts_by_symbol": counts,
        "source_input_sha256": loaded.input_sha256,
        "generator_sha256": _sha256_file(Path(__file__)),
        "chart": str(chart_path),
        "markers": str(marker_path),
        "note": (
            "This is a zoom of the canonical month-wide future-aware path, not a "
            "separately optimized two-day strategy or model result."
        ),
    }
    _write_json(args.out / SUMMARY_NAME, summary)
    artifact_hashes = {
        CHART_NAME: _sha256_file(chart_path),
        MARKERS_NAME: _sha256_file(marker_path),
        SUMMARY_NAME: _sha256_file(args.out / SUMMARY_NAME),
    }
    _write_json(args.out / MANIFEST_NAME, artifact_hashes)
    return summary | {"artifact_sha256": artifact_hashes}


def main() -> int:
    args = _parser().parse_args()
    print(json.dumps(generate(args), indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

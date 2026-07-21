#!/usr/bin/env python3
"""Plot the strict January OverWiner hindsight-oracle trades on all ten pairs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "quantbot-matplotlib"),
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ONE_MINUTE_NS = 60_000_000_000
WINDOW_START_NS = int(np.datetime64("2026-01-01T00:00:00", "ns").astype(np.int64))
WINDOW_END_NS = int(np.datetime64("2026-01-31T23:00:00", "ns").astype(np.int64))
EXPECTED_ROWS = 44_580
EXPECTED_TRADES = 3_660
ROUND_TRIP_COST_BPS = 21.0
SYMBOLS = (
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
EXPECTED_TRADE_COUNTS = {
    "BTCUSDT": 9,
    "ETHUSDT": 145,
    "SOLUSDT": 293,
    "XRPUSDT": 344,
    "BNBUSDT": 57,
    "DOGEUSDT": 311,
    "SHIBUSDT": 1_436,
    "ADAUSDT": 514,
    "AVAXUSDT": 462,
    "TRXUSDT": 89,
}
DEFAULT_DATASET = Path("data/processed/overwiner-15m-1m")
DEFAULT_PRICE_STORE = Path("data/processed/overwiner-15m-1m-set-v1")
DEFAULT_TRADES = Path(
    "labs/results/overwiner-validation-visual-report-20260702/"
    "oracle-validation-trades.csv"
)
DEFAULT_ORACLE_ARTIFACT_MANIFEST = Path(
    "labs/results/overwiner-validation-visual-report-20260702/artifact-manifest.json"
)
DEFAULT_OUT = Path("labs/results/overwiner-perfect-win-pair-chart-20260705")
CHART_NAME = "perfect-possibility-pair-close-buy-sell.png"
MARKERS_NAME = "oracle-buy-sell-markers.csv"
SUMMARY_NAME = "summary.json"
MANIFEST_NAME = "artifact-manifest.json"
REQUIRED_TRADE_COLUMNS = frozenset(
    {
        "signal_index",
        "exit_index",
        "signal_time_ns",
        "entry_time_ns",
        "exit_time_ns",
        "symbol_id",
        "symbol",
        "holding_minutes",
        "net_bps",
    }
)


@dataclass(frozen=True)
class PreparedChartData:
    timestamps: pd.DatetimeIndex
    close_prices: np.ndarray
    trades: pd.DataFrame
    symbols: tuple[str, ...]
    start_index: int
    maximum_net_reconstruction_error_bps: float


@dataclass(frozen=True)
class LoadedChartData:
    prepared: PreparedChartData
    input_sha256: dict[str, str]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot all ten January close series with strict perfect-possibility "
            "oracle buys and sells. Future-aware research visualization only."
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


def _json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON document must be an object: {path}")
    return {str(key): item for key, item in value.items()}


def _assert_file_hash(path: Path, expected: object, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    actual = _sha256_file(path)
    if not isinstance(expected, str) or actual != expected:
        raise ValueError(f"{label} hash differs from its frozen manifest")
    return actual


def _prepare_chart_data(
    timestamps_ns: np.ndarray,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    trades: pd.DataFrame,
    symbols: tuple[str, ...],
    *,
    window_start_ns: int,
    window_end_ns: int,
    round_trip_cost_bps: float,
    maximum_net_error_bps: float = 0.002,
) -> PreparedChartData:
    timestamps = np.asarray(timestamps_ns)
    opens = np.asarray(open_prices)
    closes = np.asarray(close_prices)
    if timestamps.ndim != 1 or timestamps.dtype != np.dtype("int64"):
        raise ValueError("timestamps must be one-dimensional int64 nanoseconds")
    expected_shape = (len(timestamps), len(symbols))
    if opens.shape != expected_shape or closes.shape != expected_shape:
        raise ValueError("open/close arrays must align with timestamps and symbols")
    if len(set(symbols)) != len(symbols) or not symbols:
        raise ValueError("symbols must be unique and non-empty")
    if window_end_ns <= window_start_ns:
        raise ValueError("window end must be later than its start")
    if not np.isfinite(round_trip_cost_bps) or round_trip_cost_bps < 0.0:
        raise ValueError("round-trip cost must be finite and nonnegative")

    start = int(np.searchsorted(timestamps, window_start_ns, side="left"))
    stop = int(np.searchsorted(timestamps, window_end_ns, side="left"))
    expected_window = np.arange(
        window_start_ns,
        window_end_ns,
        ONE_MINUTE_NS,
        dtype=np.int64,
    )
    window_timestamps = np.asarray(timestamps[start:stop], dtype=np.int64)
    if not np.array_equal(window_timestamps, expected_window):
        raise ValueError("requested chart window is not a complete one-minute grid")
    window_opens = np.asarray(opens[start:stop], dtype=np.float64)
    window_closes = np.asarray(closes[start:stop], dtype=np.float64)
    if not bool(
        np.isfinite(window_opens).all()
        and np.isfinite(window_closes).all()
        and (window_opens > 0.0).all()
        and (window_closes > 0.0).all()
    ):
        raise ValueError("chart window contains invalid open or close prices")

    missing = REQUIRED_TRADE_COLUMNS - set(trades.columns)
    if missing:
        raise ValueError(f"oracle trade ledger lacks columns: {sorted(missing)}")
    priced = trades.copy()
    integer_columns = (
        "signal_index",
        "exit_index",
        "signal_time_ns",
        "entry_time_ns",
        "exit_time_ns",
        "symbol_id",
        "holding_minutes",
    )
    for column in integer_columns:
        numeric = pd.to_numeric(priced[column], errors="coerce")
        if numeric.isna().any() or not bool((numeric % 1 == 0).all()):
            raise ValueError(f"oracle trade column must contain integers: {column}")
        priced[column] = numeric.astype("int64")
    priced["net_bps"] = pd.to_numeric(priced["net_bps"], errors="coerce")
    if priced["net_bps"].isna().any() or not bool(
        np.isfinite(priced["net_bps"].to_numpy(dtype=float)).all()
    ):
        raise ValueError("oracle net returns must be finite")
    if priced.empty:
        raise ValueError("oracle trade ledger is empty")

    signal_index = priced["signal_index"].to_numpy(dtype=np.int64)
    exit_index = priced["exit_index"].to_numpy(dtype=np.int64)
    pair_index = priced["symbol_id"].to_numpy(dtype=np.int64)
    holding = priced["holding_minutes"].to_numpy(dtype=np.int64)
    if bool(
        (signal_index < 0).any()
        or (exit_index >= len(window_timestamps)).any()
        or (exit_index <= signal_index).any()
        or (pair_index < 0).any()
        or (pair_index >= len(symbols)).any()
    ):
        raise ValueError("oracle trade index is outside the bounded chart window")
    if not np.array_equal(holding, exit_index - signal_index):
        raise ValueError("holding minutes do not match signal and exit indices")
    if bool((np.diff(signal_index) <= 0).any()):
        raise ValueError("oracle trades must be strictly ordered by signal index")

    expected_signal_ns = window_timestamps[signal_index]
    expected_entry_ns = expected_signal_ns + ONE_MINUTE_NS
    expected_exit_ns = window_timestamps[exit_index]
    if not np.array_equal(
        priced["signal_time_ns"].to_numpy(dtype=np.int64), expected_signal_ns
    ):
        raise ValueError("signal timestamps do not match the bounded minute grid")
    if not np.array_equal(
        priced["entry_time_ns"].to_numpy(dtype=np.int64), expected_entry_ns
    ):
        raise ValueError("buy timestamps must be the next-minute open")
    if not np.array_equal(
        priced["exit_time_ns"].to_numpy(dtype=np.int64), expected_exit_ns
    ):
        raise ValueError("sell timestamps must be the selected future close")
    if bool((expected_entry_ns[1:] <= expected_exit_ns[:-1]).any()):
        raise ValueError("oracle trades overlap")

    expected_names = np.asarray(symbols, dtype=object)[pair_index]
    if not np.array_equal(priced["symbol"].astype(str).to_numpy(), expected_names):
        raise ValueError("trade symbol names do not match their frozen symbol IDs")
    entry_open = window_opens[signal_index + 1, pair_index]
    exit_close = window_closes[exit_index, pair_index]
    reconstructed = (
        (exit_close / entry_open - 1.0) * 10_000.0 - round_trip_cost_bps
    )
    errors = reconstructed - priced["net_bps"].to_numpy(dtype=np.float64)
    maximum_error = float(np.max(np.abs(errors)))
    if maximum_error > maximum_net_error_bps:
        raise ValueError("oracle net returns do not reconcile to buy/sell marker prices")
    if bool((priced["net_bps"] <= 0.0).any()):
        raise ValueError("perfect-possibility ledger must contain only positive trades")

    priced["entry_open"] = entry_open
    priced["exit_close"] = exit_close
    priced["reconstructed_net_bps"] = reconstructed
    priced["net_reconstruction_error_bps"] = errors
    priced["signal_time"] = pd.to_datetime(expected_signal_ns, unit="ns", utc=True)
    priced["entry_time"] = pd.to_datetime(expected_entry_ns, unit="ns", utc=True)
    priced["exit_time"] = pd.to_datetime(expected_exit_ns, unit="ns", utc=True)
    return PreparedChartData(
        timestamps=pd.to_datetime(window_timestamps, unit="ns", utc=True),
        close_prices=window_closes,
        trades=priced,
        symbols=symbols,
        start_index=start,
        maximum_net_reconstruction_error_bps=maximum_error,
    )


def _load_canonical_inputs(
    dataset: Path,
    price_store: Path,
    trades_path: Path,
    oracle_artifact_manifest_path: Path,
) -> LoadedChartData:
    dataset_manifest_path = dataset / "array-manifest.json"
    price_manifest_path = price_store / "manifest.json"
    timestamps_path = dataset / "timestamps.npy"
    open_path = price_store / "open_prices.npy"
    close_path = price_store / "close_prices.npy"
    for path in (
        dataset_manifest_path,
        price_manifest_path,
        timestamps_path,
        open_path,
        close_path,
        trades_path,
        oracle_artifact_manifest_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"canonical chart input is missing: {path}")

    dataset_manifest = _json_object(dataset_manifest_path)
    symbols = tuple(str(value) for value in dataset_manifest.get("symbols", []))
    if symbols != SYMBOLS:
        raise ValueError("dataset symbol order differs from the frozen oracle universe")
    price_manifest = _json_object(price_manifest_path)
    price_arrays = price_manifest.get("arrays")
    if not isinstance(price_arrays, dict):
        raise TypeError("price-store manifest arrays must be an object")
    open_meta = price_arrays.get("open_prices")
    close_meta = price_arrays.get("close_prices")
    if not isinstance(open_meta, dict) or not isinstance(close_meta, dict):
        raise TypeError("price-store manifest lacks open/close metadata")
    oracle_manifest = _json_object(oracle_artifact_manifest_path)
    expected_trade_hash = oracle_manifest.get(trades_path.name)

    hashes = {
        str(dataset_manifest_path): _sha256_file(dataset_manifest_path),
        str(price_manifest_path): _sha256_file(price_manifest_path),
        str(timestamps_path): _sha256_file(timestamps_path),
        str(open_path): _assert_file_hash(
            open_path, open_meta.get("sha256"), "aligned open-price array"
        ),
        str(close_path): _assert_file_hash(
            close_path, close_meta.get("sha256"), "aligned close-price array"
        ),
        str(trades_path): _assert_file_hash(
            trades_path, expected_trade_hash, "strict January oracle trade ledger"
        ),
        str(oracle_artifact_manifest_path): _sha256_file(
            oracle_artifact_manifest_path
        ),
    }
    timestamps = np.load(timestamps_path, mmap_mode="r")
    opens = np.load(open_path, mmap_mode="r")
    closes = np.load(close_path, mmap_mode="r")
    trades = pd.read_csv(trades_path)
    prepared = _prepare_chart_data(
        timestamps,
        opens,
        closes,
        trades,
        symbols,
        window_start_ns=WINDOW_START_NS,
        window_end_ns=WINDOW_END_NS,
        round_trip_cost_bps=ROUND_TRIP_COST_BPS,
    )
    if len(prepared.timestamps) != EXPECTED_ROWS or len(prepared.trades) != EXPECTED_TRADES:
        raise ValueError("strict January oracle row or trade count changed")
    counts = prepared.trades["symbol"].value_counts().astype(int).to_dict()
    if counts != EXPECTED_TRADE_COUNTS:
        raise ValueError("strict January oracle per-symbol counts changed")
    return LoadedChartData(prepared=prepared, input_sha256=hashes)


def _price_label(value: float, _position: float) -> str:
    absolute = abs(value)
    if absolute < 0.001:
        return f"{value:.8f}"
    if absolute < 1.0:
        return f"{value:.5f}"
    if absolute < 100.0:
        return f"{value:.3f}"
    return f"{value:,.0f}"


def _style_axis(axis: Axes) -> None:
    axis.set_facecolor("#FFFFFF")
    axis.grid(True, color="#CBD5E1", alpha=0.50, linewidth=0.65)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#94A3B8")
    axis.tick_params(colors="#475569", labelsize=9)
    axis.yaxis.set_major_formatter(FuncFormatter(_price_label))


def _plot_chart(data: PreparedChartData, output: Path) -> None:
    figure, axes_grid = plt.subplots(
        5,
        2,
        figsize=(24, 22),
        sharex=True,
        constrained_layout=False,
    )
    figure.patch.set_facecolor("#F8FAFC")
    axes = tuple(axes_grid.flat)
    for pair_id, (symbol, axis) in enumerate(zip(data.symbols, axes, strict=True)):
        _style_axis(axis)
        axis.plot(
            data.timestamps,
            data.close_prices[:, pair_id],
            color="#334155",
            linewidth=0.72,
            alpha=0.92,
            zorder=1,
        )
        selected = data.trades[data.trades["symbol_id"] == pair_id]
        axis.scatter(
            selected["entry_time"],
            selected["entry_open"],
            marker="^",
            s=23,
            color="#16A34A",
            edgecolors="#F0FDF4",
            linewidths=0.25,
            alpha=0.82,
            zorder=3,
        )
        axis.scatter(
            selected["exit_time"],
            selected["exit_close"],
            marker="v",
            s=23,
            color="#DC2626",
            edgecolors="#FEF2F2",
            linewidths=0.25,
            alpha=0.82,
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
            mdates.WeekdayLocator(interval=1)  # type: ignore[no-untyped-call]
        )
        axis.xaxis.set_major_formatter(
            mdates.DateFormatter("%b %d")  # type: ignore[no-untyped-call]
        )
        axis.set_xlim(data.timestamps[0], data.timestamps[-1])

    for axis in axes[-2:]:
        axis.set_xlabel("January 2026 UTC", color="#475569", fontsize=10)
    legend = (
        Line2D([0], [0], color="#334155", linewidth=1.3, label="1-minute close"),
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
        "Perfect-Possibility Oracle Trade Locations — All Ten Pairs",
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
            "Strict Jan 1 00:00 – Jan 31 22:59 UTC · 3,660 hindsight-selected "
            "wins · 21 bps round-trip cost already included"
        ),
        ha="left",
        fontsize=12,
        color="#475569",
    )
    figure.text(
        0.5,
        0.50,
        "FUTURE-AWARE HINDSIGHT ORACLE · UNATTAINABLE · NOT MODEL PERFORMANCE · NO_TRADE",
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
            "Close line = completed 1m close. Green BUY = next-minute open. Red SELL = "
            "future-selected close 1–60m later. Spread, slippage, latency and fills are unmodeled."
        ),
        ha="center",
        fontsize=10.5,
        color="#475569",
    )
    figure.subplots_adjust(
        left=0.06,
        right=0.985,
        top=0.935,
        bottom=0.045,
        hspace=0.28,
        wspace=0.16,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def generate_chart(
    dataset: Path,
    price_store: Path,
    trades_path: Path,
    oracle_artifact_manifest_path: Path,
    out: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    material_paths = tuple(
        out / name for name in (CHART_NAME, MARKERS_NAME, SUMMARY_NAME, MANIFEST_NAME)
    )
    existing = [path for path in material_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"refusing to overwrite frozen chart output: {existing[0]}")
    out.mkdir(parents=True, exist_ok=True)
    loaded = _load_canonical_inputs(
        dataset,
        price_store,
        trades_path,
        oracle_artifact_manifest_path,
    )
    data = loaded.prepared
    chart_path = out / CHART_NAME
    marker_path = out / MARKERS_NAME
    _plot_chart(data, chart_path)
    marker_columns = (
        "symbol",
        "signal_time",
        "entry_time",
        "entry_open",
        "exit_time",
        "exit_close",
        "holding_minutes",
        "net_bps",
        "reconstructed_net_bps",
        "net_reconstruction_error_bps",
    )
    data.trades.loc[:, marker_columns].to_csv(marker_path, index=False)
    counts = {
        symbol: int((data.trades["symbol"] == symbol).sum()) for symbol in data.symbols
    }
    summary: dict[str, Any] = {
        "schema_version": "overwiner-perfect-possibility-pair-chart.v1",
        "status": "FUTURE_AWARE_ORACLE_VISUAL_ONLY",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "model_performance": False,
        "future_aware": True,
        "window": {
            "start": "2026-01-01T00:00:00Z",
            "end_inclusive": "2026-01-31T22:59:00Z",
            "rows": len(data.timestamps),
        },
        "symbols": list(data.symbols),
        "trades": len(data.trades),
        "wins": int((data.trades["net_bps"] > 0.0).sum()),
        "losses": int((data.trades["net_bps"] <= 0.0).sum()),
        "trade_counts_by_symbol": counts,
        "round_trip_cost_bps_already_included": ROUND_TRIP_COST_BPS,
        "buy_marker": "next-minute open after the completed signal candle",
        "sell_marker": "hindsight-selected future close 1-60 minutes later",
        "close_line": "one-minute close",
        "maximum_net_reconstruction_error_bps": (
            data.maximum_net_reconstruction_error_bps
        ),
        "input_sha256": loaded.input_sha256,
        "generator_sha256": _sha256_file(Path(__file__)),
        "limitations": [
            "The oracle knows the future pair and exit and is unattainable.",
            "It is not model performance or trading authority.",
            "Spread, slippage, latency, capacity, queueing and missed fills are unmodeled.",
            "The ten-pair mechanical universe still needs scholar review.",
        ],
        "artifacts": {
            "chart": str(chart_path),
            "markers": str(marker_path),
        },
    }
    _write_json(out / SUMMARY_NAME, summary)
    artifact_hashes = {
        CHART_NAME: _sha256_file(chart_path),
        MARKERS_NAME: _sha256_file(marker_path),
        SUMMARY_NAME: _sha256_file(out / SUMMARY_NAME),
    }
    _write_json(out / MANIFEST_NAME, artifact_hashes)
    return summary | {"artifact_sha256": artifact_hashes}


def main() -> int:
    args = _parser().parse_args()
    result = generate_chart(
        args.dataset,
        args.price_store,
        args.trades,
        args.oracle_artifact_manifest,
        args.out,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

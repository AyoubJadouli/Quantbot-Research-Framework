#!/usr/bin/env python3
"""Render a deterministic-random two-day zoom of accepted refiner trades."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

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

from quantbot.ml.overwiner import (  # noqa: E402
    ONE_MINUTE_NS,
    OverWinerArrayStore,
)
from quantbot.ml.overwiner_set_target_store import (  # noqa: E402
    OverWinerSetTargetStore,
)

DEFAULT_FEATURE_STORE = Path("data/processed/overwiner-15m-1m")
DEFAULT_PRICE_STORE = Path("data/processed/overwiner-15m-1m-set-v1")
DEFAULT_RESULT = Path(
    "labs/results/overwiner-buy-refiner/posthoc-20260705-v1"
)
DEFAULT_OUT = Path(
    "labs/results/overwiner-buy-refiner-random-pair-chart-2d-20260705"
)
CHART_NAME = "refiner-accepted-pair-close-buy-sell-random-2d.png"
MARKERS_NAME = "refiner-buy-sell-markers-random-2d.csv"
SUMMARY_NAME = "summary.json"
MANIFEST_NAME = "artifact-manifest.json"

RANDOM_SEED = 20_260_705
MINIMUM_TRADES = 5
MINIMUM_SYMBOLS = 2
ROUND_TRIP_COST_BPS = 21.0
ROBUST_COST_BPS = 31.0
EXPECTED_THRESHOLD = 0.70
EXPECTED_CANDIDATE_STARTS = 179
EXPECTED_ELIGIBLE_STARTS = 50
EXPECTED_SELECTED_INDEX = 48
EXPECTED_START = pd.Timestamp("2026-06-25T00:00:00Z")
EXPECTED_END = pd.Timestamp("2026-06-27T00:00:00Z")
EXPECTED_CLOSE_ROWS = 2_881
EXPECTED_TRADES = 37
EXPECTED_TRADED_SYMBOLS = 4

REQUIRED_TRADE_COLUMNS = frozenset(
    {
        "trade_id",
        "pair_id",
        "entry_open_index",
        "exit_open_index",
        "holding_minutes",
        "entry_price",
        "exit_price",
        "gross_bps",
        "net_bps",
        "symbol",
        "entry_time",
        "exit_time",
        "robust_net_31bps",
        "robust_profitable",
        "refiner_probability",
        "accepted",
    }
)


@dataclass(frozen=True)
class PreparedRandomWindow:
    start: pd.Timestamp
    end: pd.Timestamp
    timestamps: pd.DatetimeIndex
    close_prices: np.ndarray
    trades: pd.DataFrame
    symbols: tuple[str, ...]
    candidate_starts: int
    eligible_starts: int
    selected_index: int


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot all ten pair closes and actual refiner fills for one "
            "deterministic activity-qualified random two-day window."
        )
    )
    parser.add_argument("--feature-store", type=Path, default=DEFAULT_FEATURE_STORE)
    parser.add_argument("--price-store", type=Path, default=DEFAULT_PRICE_STORE)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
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


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def _require_hash(path: Path, expected: object, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    actual = _sha256_file(path)
    if not isinstance(expected, str) or actual != expected:
        raise ValueError(f"{label} differs from the sealed artifact manifest")
    return actual


def _boolean_series(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column]
    if values.dtype == np.dtype(bool):
        return values.astype(bool)
    normalized = values.astype(str).str.strip().str.lower()
    if not normalized.isin(("true", "false")).all():
        raise ValueError(f"trade column must contain booleans: {column}")
    return normalized.eq("true")


def _load_and_validate_trades(
    result: Path,
    feature_store: OverWinerArrayStore,
    price_store: OverWinerSetTargetStore,
) -> tuple[pd.DataFrame, float, dict[str, str]]:
    manifest_path = result / "artifact-manifest.json"
    selection_path = result / "selection-manifest.json"
    summary_path = result / "summary.json"
    trades_path = result / "accepted-score-trades.csv"
    manifest = _json_object(manifest_path)
    hashes = {
        str(manifest_path): _sha256_file(manifest_path),
        str(trades_path): _require_hash(
            trades_path,
            manifest.get(trades_path.name),
            "accepted refiner ledger",
        ),
        str(selection_path): _require_hash(
            selection_path,
            manifest.get(selection_path.name),
            "refiner selection manifest",
        ),
        str(summary_path): _require_hash(
            summary_path,
            manifest.get(summary_path.name),
            "refiner result summary",
        ),
    }
    selection = _json_object(selection_path)
    summary = _json_object(summary_path)
    if selection.get("campaign_id") != "overwiner_buy_refiner_posthoc_20260705_v1":
        raise ValueError("unexpected refiner campaign identity")
    if summary.get("status") != "ITERATIVE_BUY_REFINER_UNPROFITABLE_OR_UNSUPPORTED":
        raise ValueError("two-day chart requires the finalized rejected result")
    if summary.get("operational_action") != "NO_TRADE":
        raise ValueError("refiner operational action must remain NO_TRADE")
    threshold = float(cast(float, selection.get("selected_threshold")))
    if threshold != EXPECTED_THRESHOLD:
        raise ValueError("frozen raw refiner threshold changed")

    if feature_store.symbols != price_store.symbols:
        raise ValueError("feature and price store symbol order differs")
    if feature_store.time_rows != len(price_store.close_prices):
        raise ValueError("feature and price stores have different row counts")

    trades = pd.read_csv(trades_path)
    missing = REQUIRED_TRADE_COLUMNS - set(trades.columns)
    if missing:
        raise ValueError(f"accepted ledger lacks columns: {sorted(missing)}")
    if trades.empty:
        raise ValueError("accepted refiner ledger is empty")
    for column in (
        "trade_id",
        "pair_id",
        "entry_open_index",
        "exit_open_index",
        "holding_minutes",
    ):
        numeric = pd.to_numeric(trades[column], errors="coerce")
        if numeric.isna().any() or not bool((numeric % 1 == 0).all()):
            raise ValueError(f"trade column must contain integers: {column}")
        trades[column] = numeric.astype("int64")
    for column in (
        "entry_price",
        "exit_price",
        "gross_bps",
        "net_bps",
        "robust_net_31bps",
        "refiner_probability",
    ):
        trades[column] = pd.to_numeric(trades[column], errors="coerce")
        if trades[column].isna().any() or not bool(
            np.isfinite(trades[column].to_numpy(dtype=np.float64)).all()
        ):
            raise ValueError(f"trade column must be finite: {column}")
    trades["accepted"] = _boolean_series(trades, "accepted")
    trades["robust_profitable"] = _boolean_series(trades, "robust_profitable")
    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"] = pd.to_datetime(trades["exit_time"], utc=True)
    trades = trades.sort_values("entry_open_index", kind="stable").reset_index(drop=True)

    pair = trades["pair_id"].to_numpy(dtype=np.int64)
    entry = trades["entry_open_index"].to_numpy(dtype=np.int64)
    exit_open = trades["exit_open_index"].to_numpy(dtype=np.int64)
    if bool(
        (pair < 0).any()
        or (pair >= len(feature_store.symbols)).any()
        or (entry < 0).any()
        or (exit_open >= feature_store.time_rows).any()
        or (exit_open <= entry).any()
    ):
        raise ValueError("accepted trade index is outside the frozen panel")
    expected_symbols = np.asarray(feature_store.symbols, dtype=object)[pair]
    if not np.array_equal(trades["symbol"].to_numpy(dtype=object), expected_symbols):
        raise ValueError("accepted trade pair IDs and symbols disagree")
    timestamp_values = np.asarray(feature_store.timestamps, dtype=np.int64)
    entry_time_ns = pd.DatetimeIndex(trades["entry_time"]).as_unit("ns").asi8
    exit_time_ns = pd.DatetimeIndex(trades["exit_time"]).as_unit("ns").asi8
    if not np.array_equal(entry_time_ns, timestamp_values[entry]) or not np.array_equal(
        exit_time_ns,
        timestamp_values[exit_open],
    ):
        raise ValueError("accepted trade timestamps differ from panel indices")
    expected_entry = np.asarray(price_store.open_prices[entry, pair], dtype=np.float64)
    expected_exit = np.asarray(
        price_store.open_prices[exit_open, pair],
        dtype=np.float64,
    )
    if not np.allclose(
        trades["entry_price"].to_numpy(dtype=np.float64),
        expected_entry,
        rtol=0.0,
        atol=1e-12,
    ) or not np.allclose(
        trades["exit_price"].to_numpy(dtype=np.float64),
        expected_exit,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("accepted trade prices differ from next-open fills")
    reconstructed_gross = (expected_exit / expected_entry - 1.0) * 10_000.0
    gross = trades["gross_bps"].to_numpy(dtype=np.float64)
    if not np.allclose(gross, reconstructed_gross, rtol=0.0, atol=1e-9):
        raise ValueError("accepted trade gross return cannot be reconstructed")
    if not np.allclose(
        trades["net_bps"].to_numpy(dtype=np.float64),
        gross - ROUND_TRIP_COST_BPS,
        rtol=0.0,
        atol=1e-9,
    ) or not np.allclose(
        trades["robust_net_31bps"].to_numpy(dtype=np.float64),
        gross - ROBUST_COST_BPS,
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("accepted trade fee accounting changed")
    if not bool(trades["accepted"].all()) or bool(
        (trades["refiner_probability"] < threshold).any()
    ):
        raise ValueError("accepted ledger violates its frozen raw-score threshold")
    if not np.array_equal(
        trades["robust_profitable"].to_numpy(dtype=bool),
        gross > ROBUST_COST_BPS,
    ):
        raise ValueError("accepted trade robust labels changed")
    if len(trades) > 1 and bool(np.any(entry[1:] < exit_open[:-1])):
        raise ValueError("accepted refiner trades overlap")
    return trades, threshold, hashes


def _select_random_window(
    timestamps_ns: np.ndarray,
    close_prices: np.ndarray,
    trades: pd.DataFrame,
    symbols: tuple[str, ...],
    *,
    seed: int,
) -> PreparedRandomWindow:
    if seed != RANDOM_SEED:
        raise ValueError("published random chart requires the frozen seed 20260705")
    timestamps = pd.to_datetime(np.asarray(timestamps_ns, dtype=np.int64), unit="ns", utc=True)
    starts = pd.date_range(
        "2026-01-01T00:00:00Z",
        "2026-06-28T00:00:00Z",
        freq="D",
    )
    eligible: list[pd.Timestamp] = []
    for start in starts:
        end = start + pd.Timedelta(days=2)
        selected = trades.loc[
            (trades["entry_time"] >= start)
            & (trades["entry_time"] < end)
            & (trades["exit_time"] <= end)
        ]
        if len(selected) >= MINIMUM_TRADES and selected["symbol"].nunique() >= MINIMUM_SYMBOLS:
            eligible.append(start)
    rng = np.random.default_rng(seed)
    selected_index = int(rng.integers(0, len(eligible)))
    start = eligible[selected_index]
    end = start + pd.Timedelta(days=2)
    view_trades = trades.loc[
        (trades["entry_time"] >= start)
        & (trades["entry_time"] < end)
        & (trades["exit_time"] <= end)
    ].copy()
    time_mask = (timestamps >= start) & (timestamps <= end)
    view_times = timestamps[time_mask]
    view_closes = np.asarray(close_prices[time_mask], dtype=np.float64)
    expected_grid = np.arange(
        int(start.as_unit("ns").value),
        int(end.as_unit("ns").value) + ONE_MINUTE_NS,
        ONE_MINUTE_NS,
        dtype=np.int64,
    )
    if not np.array_equal(view_times.astype("int64"), expected_grid):
        raise ValueError("random two-day close slice is not a complete minute grid")
    if (
        len(starts) != EXPECTED_CANDIDATE_STARTS
        or len(eligible) != EXPECTED_ELIGIBLE_STARTS
        or selected_index != EXPECTED_SELECTED_INDEX
        or start != EXPECTED_START
        or end != EXPECTED_END
        or len(view_times) != EXPECTED_CLOSE_ROWS
        or len(view_trades) != EXPECTED_TRADES
        or view_trades["symbol"].nunique() != EXPECTED_TRADED_SYMBOLS
    ):
        raise ValueError("deterministic random two-day selection changed")
    return PreparedRandomWindow(
        start=start,
        end=end,
        timestamps=view_times,
        close_prices=view_closes,
        trades=view_trades.reset_index(drop=True),
        symbols=symbols,
        candidate_starts=len(starts),
        eligible_starts=len(eligible),
        selected_index=selected_index,
    )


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


def _plot(window: PreparedRandomWindow, output: Path, threshold: float) -> None:
    figure, axes_grid = plt.subplots(5, 2, figsize=(24, 22), sharex=True)
    figure.patch.set_facecolor("#F8FAFC")
    axes = tuple(axes_grid.flat)
    for pair_id, (symbol, axis) in enumerate(zip(window.symbols, axes, strict=True)):
        _style_axis(axis)
        axis.plot(
            window.timestamps,
            window.close_prices[:, pair_id],
            color="#334155",
            linewidth=0.95,
            alpha=0.95,
            zorder=1,
        )
        selected = window.trades.loc[window.trades["pair_id"] == pair_id]
        axis.scatter(
            selected["entry_time"],
            selected["entry_price"],
            marker="^",
            s=48,
            color="#16A34A",
            edgecolors="#F0FDF4",
            linewidths=0.4,
            alpha=0.92,
            zorder=3,
        )
        axis.scatter(
            selected["exit_time"],
            selected["exit_price"],
            marker="v",
            s=48,
            color="#DC2626",
            edgecolors="#FEF2F2",
            linewidths=0.4,
            alpha=0.92,
            zorder=3,
        )
        wins = int((selected["net_bps"] > 0.0).sum())
        axis.set_title(
            f"{symbol}  ·  {len(selected):,} accepted trades  ·  {wins:,} net wins",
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
        axis.set_xlim(window.start, window.end)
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
            label="BUY · actual next-open fill",
        ),
        Line2D(
            [0],
            [0],
            marker="v",
            linestyle="None",
            markerfacecolor="#DC2626",
            markeredgecolor="#DC2626",
            markersize=8,
            label="SELL · actual next-open fill",
        ),
    )
    figure.suptitle(
        "OverWiner Buy Refiner — Deterministic Two-Day Diagnostic",
        x=0.055,
        y=0.995,
        ha="left",
        fontsize=22,
        fontweight="bold",
        color="#0F172A",
    )
    figure.text(
        0.055,
        0.974,
        (
            "June 25–26, 2026 UTC · 37 accepted trades · activity-qualified PCG64 draw "
            f"(seed {RANDOM_SEED}) · raw uncalibrated threshold {threshold:.2f}"
        ),
        ha="left",
        fontsize=12,
        color="#475569",
    )
    figure.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    figure.text(
        0.5,
        0.50,
        "POST-HOC CONSUMED BACKTEST · UNPROFITABLE · RESEARCH ONLY · NO_TRADE",
        ha="center",
        va="center",
        rotation=19,
        fontsize=25,
        fontweight="bold",
        color="#DC2626",
        alpha=0.10,
    )
    figure.text(
        0.5,
        0.012,
        (
            "Green/red triangles are actual next-open fills. Rejected base intervals stay cash "
            "and are not rescheduled. The activity filter ignores PnL and is not representative."
        ),
        ha="center",
        fontsize=10.5,
        color="#475569",
    )
    figure.subplots_adjust(
        left=0.06,
        right=0.985,
        top=0.915,
        bottom=0.055,
        hspace=0.31,
        wspace=0.16,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)


def _performance(net_bps: np.ndarray) -> dict[str, float | int]:
    net = np.asarray(net_bps, dtype=np.float64)
    factors = 1.0 + net / 10_000.0
    if not bool(np.isfinite(factors).all() and (factors > 0.0).all()):
        raise ValueError("two-day trade path contains an invalid equity factor")
    total_log = float(np.log(factors).sum())
    return {
        "trades": len(net),
        "wins": int((net > 0.0).sum()),
        "win_rate": float((net > 0.0).mean()),
        "mean_net_bps": float(net.mean()),
        "total_log_return": total_log,
        "compounded_return_bps": float(np.expm1(total_log) * 10_000.0),
    }


def generate(args: argparse.Namespace) -> dict[str, Any]:
    output_paths = tuple(
        args.out / name
        for name in (CHART_NAME, MARKERS_NAME, SUMMARY_NAME, MANIFEST_NAME)
    )
    existing = [path for path in output_paths if path.exists()]
    if existing and not bool(args.overwrite):
        raise FileExistsError(f"refusing to overwrite random two-day output: {existing[0]}")
    args.out.mkdir(parents=True, exist_ok=True)

    feature_store = OverWinerArrayStore.open(args.feature_store)
    price_store = OverWinerSetTargetStore.open(args.price_store, verify_hashes=True)
    trades, threshold, hashes = _load_and_validate_trades(
        args.result,
        feature_store,
        price_store,
    )
    window = _select_random_window(
        feature_store.timestamps,
        price_store.close_prices,
        trades,
        feature_store.symbols,
        seed=int(args.seed),
    )
    chart_path = args.out / CHART_NAME
    markers_path = args.out / MARKERS_NAME
    _plot(window, chart_path, threshold)
    marker_columns = (
        "trade_id",
        "symbol",
        "entry_time",
        "entry_price",
        "exit_time",
        "exit_price",
        "holding_minutes",
        "gross_bps",
        "net_bps",
        "robust_net_31bps",
        "refiner_probability",
    )
    window.trades.loc[:, marker_columns].to_csv(markers_path, index=False)
    counts = {
        symbol: int((window.trades["symbol"] == symbol).sum())
        for symbol in window.symbols
    }
    source_paths = (
        args.feature_store / "array-manifest.json",
        args.feature_store / "timestamps.npy",
        args.price_store / "manifest.json",
        args.price_store / "open_prices.npy",
        args.price_store / "close_prices.npy",
    )
    for path in source_paths:
        hashes[str(path)] = _sha256_file(path)
    net_21 = window.trades["gross_bps"].to_numpy(dtype=np.float64) - 21.0
    net_31 = window.trades["gross_bps"].to_numpy(dtype=np.float64) - 31.0
    summary: dict[str, Any] = {
        "schema_version": "overwiner-buy-refiner-random-two-day-visual.v1",
        "status": "POSTHOC_CONSUMED_REFINER_TWO_DAY_VISUAL_UNPROFITABLE",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "post_hoc_consumed_evidence": True,
        "view_start": window.start.isoformat(),
        "view_end_inclusive": window.end.isoformat(),
        "duration_hours": 48,
        "close_rows_including_endpoint": len(window.timestamps),
        "trades": len(window.trades),
        "trade_counts_by_symbol": counts,
        "maximum_symbol_trade_share": float(max(counts.values()) / len(window.trades)),
        "selected_raw_sigmoid_threshold": threshold,
        "threshold_is_calibrated_probability": False,
        "performance_21bps": _performance(net_21),
        "performance_31bps": _performance(net_31),
        "random_selection": {
            "algorithm": "NumPy PCG64 via default_rng",
            "seed": int(args.seed),
            "candidate_start_count": window.candidate_starts,
            "candidate_start_range": ["2026-01-01", "2026-06-28"],
            "window_semantics": "[start, start + 2 days), exit <= end",
            "eligibility": {
                "minimum_complete_trades": MINIMUM_TRADES,
                "minimum_unique_symbols": MINIMUM_SYMBOLS,
                "pnl_used": False,
            },
            "eligible_start_count": window.eligible_starts,
            "selected_zero_based_index": window.selected_index,
            "rerolled": False,
            "representative_sample": False,
        },
        "source_input_sha256": dict(sorted(hashes.items())),
        "generator_sha256": _sha256_file(Path(__file__)),
        "chart": str(chart_path),
        "markers": str(markers_path),
        "note": (
            "Activity-qualified overlapping windows favor active regimes. This deterministic "
            "draw visualizes frozen accepted trades and is not a new backtest or typical sample."
        ),
    }
    _write_json(args.out / SUMMARY_NAME, summary)
    artifact_hashes = {
        CHART_NAME: _sha256_file(chart_path),
        MARKERS_NAME: _sha256_file(markers_path),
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

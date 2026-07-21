#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "quantbot-matplotlib")
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from quantbot.ml.overwiner import OverWinerArrayStore  # noqa: E402
from quantbot.research.overwiner_validation_report import (  # noqa: E402
    ValidationOracleResult,
    optimize_validation_oracle,
)

WINDOW_START = np.datetime64("2026-01-01T00:00:00", "ns")
WINDOW_END_EXCLUSIVE = np.datetime64("2026-01-31T23:00:00", "ns")
STARTING_CASH = 100.0
ROUND_TRIP_COST_BPS = 21.0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate same-window January charts for the future-aware OverWiner "
            "oracle and the causal validation result. Research only; no order path."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/processed/overwiner-15m-1m"),
    )
    parser.add_argument(
        "--campaign-dir",
        type=Path,
        default=Path("labs/results/overwiner-causal-training/full-20260702-v1"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/overwiner-validation-visual-report-20260702"),
    )
    return parser


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            return "Infinity" if number > 0.0 else "-Infinity" if number < 0.0 else None
        return number
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _oracle_frame(result: ValidationOracleResult) -> pd.DataFrame:
    frame = pd.DataFrame([asdict(trade) for trade in result.trades])
    for name in ("signal_time_ns", "entry_time_ns", "exit_time_ns"):
        frame[name.removesuffix("_ns")] = pd.to_datetime(frame[name], unit="ns", utc=True)
    return frame


def _equity_path(
    trades: pd.DataFrame,
    *,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    if trades.empty:
        return pd.DatetimeIndex([window_start, window_end]), np.array(
            [STARTING_CASH, STARTING_CASH], dtype=np.float64
        )
    net = trades["net_bps"].to_numpy(dtype=np.float64)
    equity = STARTING_CASH * np.exp(np.cumsum(np.log1p(net / 10_000.0)))
    times = pd.DatetimeIndex(
        [window_start, *pd.to_datetime(trades["exit_time"], utc=True), window_end]
    )
    values = np.concatenate(([STARTING_CASH], equity, [equity[-1]]))
    return times, values


def _causal_equity_path(
    trades: pd.DataFrame,
    *,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    normalized = trades.rename(columns={"realized_net_bps": "net_bps"}).copy()
    normalized["exit_time"] = pd.to_datetime(normalized["exit_time_ns"], unit="ns", utc=True)
    return _equity_path(normalized, window_start=window_start, window_end=window_end)


def _style_axis(axis: Axes) -> None:
    axis.grid(True, color="#CBD5E1", alpha=0.55, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(colors="#334155")


def _plot_oracle(
    path: Path,
    result: ValidationOracleResult,
    trades: pd.DataFrame,
    *,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> None:
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(14, 9),
        gridspec_kw={"height_ratios": [2.1, 1.0]},
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#F8FAFC")
    for axis in axes:
        axis.set_facecolor("#FFFFFF")
        _style_axis(axis)

    equity_times, equity = _equity_path(
        trades, window_start=window_start, window_end=window_end
    )
    axes[0].step(
        equity_times,
        np.log10(equity),
        where="post",
        color="#7C3AED",
        linewidth=2.0,
        label="Future-aware oracle equity",
    )
    axes[0].fill_between(
        equity_times,
        np.log10(equity),
        np.log10(STARTING_CASH),
        step="post",
        color="#8B5CF6",
        alpha=0.14,
    )
    axes[0].set_ylabel("log10 equity (USDT)")
    axes[0].set_xlim(window_start, window_end)
    axes[0].legend(loc="upper left", frameon=False)
    axes[0].set_title(
        "Future-Aware Perfect-Possibility Oracle — January 2026",
        loc="left",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
    )
    axes[0].text(
        0.01,
        0.90,
        (
            f"100 → {result.final_cash:,.2f} USDT  |  "
            f"{len(result.trades):,} trades  |  100% wins  |  "
            f"{result.exposure_fraction:.1%} exposure"
        ),
        transform=axes[0].transAxes,
        fontsize=11,
        color="#334155",
    )
    axes[0].text(
        0.5,
        0.48,
        "FUTURE-AWARE • UNATTAINABLE • NOT MODEL PERFORMANCE",
        transform=axes[0].transAxes,
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#DC2626",
        alpha=0.36,
        rotation=10,
    )

    daily = trades.assign(day=trades["exit_time"].dt.floor("D")).groupby("day").agg(
        sum_net_bps=("net_bps", "sum"), trades=("net_bps", "size")
    )
    axes[1].bar(
        daily.index,
        daily["sum_net_bps"],
        width=0.82,
        color="#A78BFA",
        alpha=0.8,
        label="Daily sum net bps",
    )
    axes[1].set_ylabel("Daily sum net bps")
    axes[1].set_xlim(window_start, window_end)
    second = axes[1].twinx()
    second.plot(
        daily.index,
        daily["trades"],
        color="#0F766E",
        linewidth=1.6,
        marker="o",
        markersize=3,
        label="Trades/day",
    )
    second.set_ylabel("Trades/day", color="#0F766E")
    second.spines["top"].set_visible(False)
    axes[1].xaxis.set_major_locator(
        mdates.WeekdayLocator(interval=1)  # type: ignore[no-untyped-call]
    )
    axes[1].xaxis.set_major_formatter(
        mdates.DateFormatter("%b %d")  # type: ignore[no-untyped-call]
    )
    axes[1].set_xlabel(
        "Same strict validation window: Jan 1 00:00 – Jan 31 22:59 UTC\n"
        "Future-best pair/exit, non-overlapping, net of 21 bps; spread/slippage unmodeled.",
        labelpad=8,
    )
    lines, labels = axes[1].get_legend_handles_labels()
    lines2, labels2 = second.get_legend_handles_labels()
    axes[1].legend(lines + lines2, labels + labels2, loc="upper left", frameon=False)
    figure.savefig(path, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)


def _plot_causal(
    path: Path,
    trades: pd.DataFrame,
    summary: dict[str, Any],
    *,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> None:
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(14, 9),
        gridspec_kw={"height_ratios": [2.1, 1.0]},
        constrained_layout=True,
    )
    figure.patch.set_facecolor("#F8FAFC")
    for axis in axes:
        axis.set_facecolor("#FFFFFF")
        _style_axis(axis)

    times, equity = _causal_equity_path(
        trades, window_start=window_start, window_end=window_end
    )
    axes[0].plot(
        [window_start, window_end],
        [STARTING_CASH, STARTING_CASH],
        color="#0F766E",
        linewidth=3.0,
        label="Operational policy: NO_TRADE",
    )
    axes[0].step(
        times,
        equity,
        where="post",
        color="#EA580C",
        linewidth=2.0,
        marker="o",
        markersize=5,
        label="Rejected validation-tuned diagnostic",
    )
    axes[0].set_ylabel("Equity from 100 USDT")
    axes[0].set_xlim(window_start, window_end)
    padding = max(0.25, float(np.ptp(equity)) * 0.20)
    axes[0].set_ylim(
        min(STARTING_CASH, float(equity.min())) - padding,
        float(equity.max()) + padding,
    )
    axes[0].legend(loc="upper right", frameon=False)
    axes[0].set_title(
        "Causal OverWiner Validation — Operational vs Rejected Diagnostic",
        loc="left",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
    )
    diagnostic = summary["validation_diagnostic"]
    axes[0].text(
        0.01,
        0.87,
        (
            "0 / 1,536 candidates accepted → operational capital stayed at 100 USDT\n"
            f"Rejected diagnostic: {diagnostic['trades']} trades, {diagnostic['wins']} wins, "
            f"{diagnostic['sum_net_bps']:.2f} summed net bps"
        ),
        transform=axes[0].transAxes,
        fontsize=11,
        color="#334155",
    )
    axes[0].text(
        0.5,
        0.47,
        "VALIDATION-TUNED DIAGNOSTIC • REJECTED",
        transform=axes[0].transAxes,
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#DC2626",
        alpha=0.35,
        rotation=8,
    )

    trade_times = pd.to_datetime(trades["exit_time_ns"], unit="ns", utc=True)
    returns = trades["realized_net_bps"].to_numpy(dtype=float)
    colors = np.where(returns > 0.0, "#16A34A", "#DC2626")
    axes[1].bar(trade_times, returns, width=0.75, color=colors, alpha=0.85)
    axes[1].axhline(0.0, color="#334155", linewidth=1.0)
    for timestamp, value, symbol in zip(
        trade_times, returns, trades["symbol"], strict=True
    ):
        axes[1].annotate(
            f"{symbol}\n{value:+.1f} bps",
            (timestamp, value),
            xytext=(0, 8 if value >= 0 else -28),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color="#334155",
        )
    axes[1].set_ylabel("Realized net bps")
    axes[1].set_xlim(window_start, window_end)
    axes[1].xaxis.set_major_locator(
        mdates.WeekdayLocator(interval=1)  # type: ignore[no-untyped-call]
    )
    axes[1].xaxis.set_major_formatter(
        mdates.DateFormatter("%b %d")  # type: ignore[no-untyped-call]
    )
    axes[1].set_xlabel(
        "Same strict validation window: Jan 1 00:00 – Jan 31 22:59 UTC\n"
        "Fixed 60m diagnostic, dynamic pair, net of 21 bps; spread/slippage unmodeled.",
        labelpad=8,
    )
    axes[1].text(
        0.01,
        0.92,
        "Failed: minimum 30 trades, Brier ≤ 0.30, ECE ≤ 0.20",
        transform=axes[1].transAxes,
        fontsize=10,
        color="#991B1B",
    )
    figure.savefig(path, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)


def main() -> int:
    args = _parser().parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    store = OverWinerArrayStore.open(args.dataset_dir)
    start_ns = int(WINDOW_START.astype(np.int64))
    end_ns = int(WINDOW_END_EXCLUSIVE.astype(np.int64))
    start = int(np.searchsorted(store.timestamps, start_ns, side="left"))
    stop = int(np.searchsorted(store.timestamps, end_ns, side="left"))
    if start >= stop or int(store.timestamps[start]) != start_ns:
        raise ValueError("strict validation window is absent from the dataset")
    if stop - start != 44_580:
        raise ValueError("strict validation window must contain exactly 44,580 rows")
    window_slice = slice(start, stop)

    oracle = optimize_validation_oracle(
        store.timestamps[window_slice],
        store.targets["best_net_by_exit_minute"][window_slice],
        store.targets["best_pair_by_exit_minute"][window_slice],
        store.symbols,
        starting_cash=STARTING_CASH,
    )
    oracle_trades = _oracle_frame(oracle)
    if oracle_trades.empty or oracle_trades["exit_time_ns"].max() >= end_ns:
        raise RuntimeError("oracle result is empty or crosses the comparison window")

    summary_path = args.campaign_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["frozen_operational_policy"]["enabled"] is not False:
        raise ValueError("report expects the frozen operational NO_TRADE result")
    causal_path = args.campaign_dir / "trades-validation-diagnostic.csv"
    causal_trades = pd.read_csv(causal_path)
    if len(causal_trades) != int(summary["validation_diagnostic"]["trades"]):
        raise ValueError("causal validation ledger does not match the campaign summary")
    if bool(
        (causal_trades["signal_time_ns"] < start_ns).any()
        or (causal_trades["exit_time_ns"] >= end_ns).any()
    ):
        raise ValueError("causal diagnostic trade crosses the strict validation window")

    window_start = pd.Timestamp(WINDOW_START, tz="UTC")
    window_end = pd.Timestamp(WINDOW_END_EXCLUSIVE, tz="UTC") - pd.Timedelta(minutes=1)
    oracle_image = args.out / "oracle-perfect-possibility-validation.png"
    causal_image = args.out / "causal-validation-backtest.png"
    _plot_oracle(
        oracle_image,
        oracle,
        oracle_trades,
        window_start=window_start,
        window_end=window_end,
    )
    _plot_causal(
        causal_image,
        causal_trades,
        summary,
        window_start=window_start,
        window_end=window_end,
    )

    oracle_trades.to_csv(args.out / "oracle-validation-trades.csv", index=False)
    net = oracle_trades["net_bps"].to_numpy(dtype=float)
    holds = oracle_trades["holding_minutes"].to_numpy(dtype=float)
    causal = summary["validation_diagnostic"]
    comparison = {
        "status": "research_only_no_orders",
        "window": {
            "start": "2026-01-01T00:00:00Z",
            "end_inclusive": "2026-01-31T22:59:00Z",
            "rows": stop - start,
            "boundary_rule": "signals and exits must both remain inside the strict window",
        },
        "starting_cash_usdt": STARTING_CASH,
        "round_trip_cost_bps_already_included": ROUND_TRIP_COST_BPS,
        "spread_bps_modeled": 0.0,
        "slippage_bps_modeled": 0.0,
        "oracle": {
            "authority": "none_future_aware_unattainable",
            "trades": len(oracle.trades),
            "wins": oracle.wins,
            "losses": len(oracle.trades) - oracle.wins,
            "win_rate": oracle.wins / len(oracle.trades),
            "sum_net_bps": oracle.sum_net_bps,
            "average_net_bps": float(np.mean(net)),
            "median_net_bps": float(np.median(net)),
            "minimum_net_bps": float(np.min(net)),
            "maximum_net_bps": float(np.max(net)),
            "total_log_return": oracle.total_log_return,
            "compounded_return_bps": oracle.compounded_return_bps,
            "final_cash_usdt": oracle.final_cash,
            "final_log10_cash": oracle.final_log10_cash,
            "exposure_fraction": oracle.exposure_fraction,
            "maximum_closed_trade_drawdown_bps": 0.0,
            "average_holding_minutes": float(np.mean(holds)),
            "median_holding_minutes": float(np.median(holds)),
            "p90_holding_minutes": float(np.quantile(holds, 0.90)),
            "declared_fee_drag_bps": len(oracle.trades) * ROUND_TRIP_COST_BPS,
        },
        "causal_operational": {
            "status": "NO_TRADE",
            "accepted_candidates": 0,
            "candidate_count": summary["frozen_operational_policy"]["candidate_count"],
            "trades": 0,
            "sum_net_bps": 0.0,
            "final_cash_usdt": STARTING_CASH,
            "reason": summary["frozen_operational_policy"]["reason"],
        },
        "causal_rejected_diagnostic": {
            "authority": "none_validation_tuned_rejected",
            "candidate": summary["diagnostic_policy"]["candidate"],
            "trades": causal["trades"],
            "wins": causal["wins"],
            "win_rate": causal["win_rate"],
            "sum_net_bps": causal["sum_net_bps"],
            "compounded_return_bps": causal["compounded_return_bps"],
            "final_cash_usdt": STARTING_CASH * np.exp(causal["total_log_return"]),
            "maximum_drawdown_bps": causal["maximum_drawdown_bps"],
            "exposure_fraction": causal["exposure_fraction"],
            "positive_brier_score": causal["positive_calibration"]["brier_score"],
            "positive_ece": causal["positive_calibration"][
                "expected_calibration_error"
            ],
            "rejection_reasons": [
                "insufficient_trades",
                "brier_limit",
                "calibration_error_limit",
            ],
        },
        "source_artifacts": {
            "campaign_summary": str(summary_path),
            "campaign_summary_sha256": _sha256_file(summary_path),
            "causal_trade_ledger": str(causal_path),
            "causal_trade_ledger_sha256": _sha256_file(causal_path),
        },
    }
    comparison_path = args.out / "comparison.json"
    _write_json(comparison_path, comparison)
    artifact_paths = (
        oracle_image,
        causal_image,
        args.out / "oracle-validation-trades.csv",
        comparison_path,
    )
    _write_json(
        args.out / "artifact-manifest.json",
        {path.name: _sha256_file(path) for path in artifact_paths},
    )
    print(json.dumps(_json_safe(comparison), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

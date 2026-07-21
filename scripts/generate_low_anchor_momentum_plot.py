#!/usr/bin/env python3
"""Render the immutable low-anchor descriptive backtest as one audit-friendly PNG."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "quantbot-matplotlib"),
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

DEFAULT_RUN = Path("labs/results/low-anchor-momentum/full-20260703-v1")
DEFAULT_OUTPUT = DEFAULT_RUN / "plots/low-anchor-momentum-backtest.png"
PROFILE_NAMES = (
    "primary_above_low_fixed_3h",
    "above_low_dynamic_trail_3h",
    "above_low_fixed_3m",
    "below_low_fixed_3h",
    "above_low_trade_through_3h",
)
PROFILE_LABELS = {
    "primary_above_low_fixed_3h": "Above-low fixed · 3h",
    "above_low_dynamic_trail_3h": "Above-low trail · 3h",
    "above_low_fixed_3m": "Above-low fixed · 3m",
    "below_low_fixed_3h": "Below-low fixed · 3h",
    "above_low_trade_through_3h": "Trade-through fixed · 3h",
}
PROFILE_COLORS = {
    "primary_above_low_fixed_3h": "#2F6BFF",
    "above_low_dynamic_trail_3h": "#12A594",
    "above_low_fixed_3m": "#E35454",
    "below_low_fixed_3h": "#8A5CF5",
    "above_low_trade_through_3h": "#E89A2D",
}
MONTHS = tuple(str(value) for value in pd.period_range("2025-04", "2026-06", freq="M"))
REQUIRED_TRADE_COLUMNS = frozenset(
    {
        "profile_name",
        "exit_bar_open_time_ns",
        "exit_reason",
        "net_return_bps",
        "stressed_net_return_bps",
    }
)
REQUIRED_MONTHLY_COLUMNS = frozenset(
    {
        "profile_name",
        "period_id",
        "trades",
        "stressed_compounded_return_bps",
    }
)


@dataclass(frozen=True)
class PlotInputs:
    summary: dict[str, Any]
    trades: pd.DataFrame
    monthly: pd.DataFrame
    input_sha256: dict[str, str]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a descriptive, OHLC-proxy, NO_TRADE visualization from an "
            "immutable low-anchor result directory."
        )
    )
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    return parser


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _load_inputs(run: Path) -> PlotInputs:
    paths = {
        "summary.json": run / "summary.json",
        "trades.csv": run / "trades.csv",
        "monthly.csv": run / "monthly.csv",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"immutable plot input is missing: {path}")
    before = {name: _sha256_file(path) for name, path in paths.items()}
    summary = _mapping(
        json.loads(paths["summary.json"].read_text(encoding="utf-8")),
        "summary",
    )
    if summary.get("status") != "NO_SUPPORTED_LOW_ANCHOR_MOMENTUM_PROFILE":
        raise ValueError("plot requires the frozen rejected full-run status")
    if (
        summary.get("operational_action") != "NO_TRADE"
        or summary.get("smoke") is not False
        or summary.get("evidence_eligible") is not True
    ):
        raise ValueError("plot input lost its full-run NO_TRADE safety boundary")
    trades = pd.read_csv(paths["trades.csv"])
    monthly = pd.read_csv(paths["monthly.csv"])
    missing_trades = REQUIRED_TRADE_COLUMNS - set(trades.columns)
    missing_monthly = REQUIRED_MONTHLY_COLUMNS - set(monthly.columns)
    if missing_trades:
        raise ValueError(f"trades.csv lacks required columns: {sorted(missing_trades)}")
    if missing_monthly:
        raise ValueError(f"monthly.csv lacks required columns: {sorted(missing_monthly)}")
    _validate_profiles(summary, trades, monthly)
    _validate_numeric(trades, monthly)
    after = {name: _sha256_file(path) for name, path in paths.items()}
    if after != before:
        raise RuntimeError("immutable plot inputs changed while being read")
    return PlotInputs(summary=summary, trades=trades, monthly=monthly, input_sha256=before)


def _validate_profiles(
    summary: Mapping[str, object],
    trades: pd.DataFrame,
    monthly: pd.DataFrame,
) -> None:
    raw_profiles = summary.get("profiles")
    if not isinstance(raw_profiles, Sequence) or isinstance(raw_profiles, (str, bytes)):
        raise TypeError("summary profiles must be a sequence")
    names = tuple(
        str(_mapping(item, "profile result").get("profile", {}).get("name"))
        if isinstance(_mapping(item, "profile result").get("profile"), Mapping)
        else ""
        for item in raw_profiles
    )
    if names != PROFILE_NAMES:
        raise ValueError("summary profile order differs from the frozen five profiles")
    if set(trades["profile_name"].astype(str)) != set(PROFILE_NAMES):
        raise ValueError("trades.csv does not contain exactly the five frozen profiles")
    if set(monthly["profile_name"].astype(str)) != set(PROFILE_NAMES):
        raise ValueError("monthly.csv does not contain exactly the five frozen profiles")
    month_pairs = set(
        zip(
            monthly["profile_name"].astype(str),
            monthly["period_id"].astype(str),
            strict=True,
        )
    )
    expected_pairs = {(profile, month) for profile in PROFILE_NAMES for month in MONTHS}
    if month_pairs != expected_pairs or len(monthly) != len(expected_pairs):
        raise ValueError("monthly.csv must contain one row per frozen profile/month")


def _validate_numeric(trades: pd.DataFrame, monthly: pd.DataFrame) -> None:
    for frame, columns in (
        (
            trades,
            (
                "exit_bar_open_time_ns",
                "net_return_bps",
                "stressed_net_return_bps",
            ),
        ),
        (monthly, ("trades", "stressed_compounded_return_bps")),
    ):
        values = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
        if values.isna().any().any() or not bool(np.isfinite(values.to_numpy()).all()):
            raise ValueError("plot inputs contain non-finite numeric values")
    if bool((trades["net_return_bps"] <= -10_000.0).any()) or bool(
        (trades["stressed_net_return_bps"] <= -10_000.0).any()
    ):
        raise ValueError("trade return implies a non-positive equity factor")


def _summary_profiles(summary: Mapping[str, object]) -> dict[str, dict[str, Any]]:
    rows = summary.get("profiles")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise TypeError("summary profiles must be a sequence")
    result: dict[str, dict[str, Any]] = {}
    for raw in rows:
        row = _mapping(raw, "profile result")
        profile = _mapping(row.get("profile"), "profile definition")
        result[str(profile["name"])] = row
    return result


def _equity_curves(
    trades: pd.DataFrame,
    summary: Mapping[str, object],
) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]]:
    summaries = _summary_profiles(summary)
    result: dict[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]] = {}
    for profile in PROFILE_NAMES:
        rows = trades[trades["profile_name"] == profile].copy()
        rows = rows.sort_values(["exit_bar_open_time_ns", "exit_index", "attempt_index"])
        dates = pd.DatetimeIndex(pd.to_datetime(rows["exit_bar_open_time_ns"], unit="ns", utc=True))
        base = rows["net_return_bps"].to_numpy(dtype=np.float64)
        stress = rows["stressed_net_return_bps"].to_numpy(dtype=np.float64)
        base_equity = np.exp(np.cumsum(np.log1p(base / 10_000.0))) * 100.0
        stress_equity = np.exp(np.cumsum(np.log1p(stress / 10_000.0))) * 100.0
        expected_base = float(
            _mapping(summaries[profile].get("base_performance"), "base performance")[
                "compounded_return_bps"
            ]
        )
        expected_stress = float(
            _mapping(
                summaries[profile].get("stressed_performance"),
                "stressed performance",
            )["compounded_return_bps"]
        )
        observed_base = (base_equity[-1] / 100.0 - 1.0) * 10_000.0
        observed_stress = (stress_equity[-1] / 100.0 - 1.0) * 10_000.0
        if not np.isclose(observed_base, expected_base, rtol=0.0, atol=1e-7):
            raise ValueError(f"{profile} base equity does not reproduce summary")
        if not np.isclose(observed_stress, expected_stress, rtol=0.0, atol=1e-7):
            raise ValueError(f"{profile} stress equity does not reproduce summary")
        result[profile] = (dates, base_equity, stress_equity)
    return result


def _style_axis(axis: Axes) -> None:
    axis.set_facecolor("#FAFBFD")
    axis.grid(True, color="#DCE2EA", linewidth=0.7, alpha=0.75)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#AAB4C0")
    axis.tick_params(colors="#3B4654", labelsize=8)


def _plot_equity(
    axis: Axes,
    curves: Mapping[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]],
) -> None:
    for profile in PROFILE_NAMES:
        dates, base, stress = curves[profile]
        color = PROFILE_COLORS[profile]
        label = PROFILE_LABELS[profile]
        start = dates[0] - pd.Timedelta(minutes=1)
        x = dates.insert(0, start)
        axis.plot(x, np.insert(base, 0, 100.0), color=color, linewidth=1.6, label=label)
        axis.plot(
            x,
            np.insert(stress, 0, 100.0),
            color=color,
            linewidth=1.0,
            linestyle="--",
            alpha=0.62,
        )
    axis.set_yscale("log")
    axis.set_title("Sequential full-slot equity", loc="left", fontsize=12, weight="bold")
    axis.set_ylabel("Capital retained (%) · log scale", fontsize=9)
    axis.legend(ncol=2, frameon=False, fontsize=8, loc="lower left")
    axis.text(
        0.99,
        0.98,
        "solid = net 21 bps  ·  dashed = +10 bps stress",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#596575",
    )
    _style_axis(axis)


def _plot_monthly(axis: Axes, monthly: pd.DataFrame) -> None:
    pivot = (
        monthly.pivot(
            index="profile_name",
            columns="period_id",
            values="stressed_compounded_return_bps",
        )
        .reindex(index=PROFILE_NAMES, columns=MONTHS)
        .astype(float)
    )
    values = pivot.to_numpy()
    bound = max(float(np.max(np.abs(values))), 1.0)
    image = axis.imshow(
        values,
        aspect="auto",
        cmap="RdYlGn",
        norm=TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound),
        interpolation="nearest",
    )
    axis.set_title(
        "Monthly stressed compounded return",
        loc="left",
        fontsize=12,
        weight="bold",
    )
    axis.set_xticks(np.arange(len(MONTHS)), [month[2:] for month in MONTHS], rotation=55)
    axis.set_yticks(
        np.arange(len(PROFILE_NAMES)),
        [PROFILE_LABELS[name] for name in PROFILE_NAMES],
    )
    axis.tick_params(labelsize=8)
    axis.set_xlabel("Exit-bar UTC month", fontsize=9)
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.027, pad=0.02)
    colorbar.set_label("bps", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    for spine in axis.spines.values():
        spine.set_visible(False)


def _plot_fills(axis: Axes, summary: Mapping[str, object]) -> None:
    profiles = _summary_profiles(summary)
    y = np.arange(len(PROFILE_NAMES))
    fill_rates = np.asarray([float(profiles[name]["fill_rate"]) for name in PROFILE_NAMES])
    attempts = np.asarray([int(profiles[name]["attempt_count"]) for name in PROFILE_NAMES])
    fills = np.asarray([int(profiles[name]["filled_attempts"]) for name in PROFILE_NAMES])
    colors = [PROFILE_COLORS[name] for name in PROFILE_NAMES]
    axis.barh(y, fill_rates * 100.0, color=colors, height=0.58, alpha=0.9)
    axis.set_yticks(y, [PROFILE_LABELS[name] for name in PROFILE_NAMES])
    axis.invert_yaxis()
    axis.set_xlim(0.0, max(55.0, float(fill_rates.max() * 112.0)))
    axis.set_xlabel("Filled attempts (%)", fontsize=9)
    axis.set_title("Attempt-to-fill mechanics", loc="left", fontsize=12, weight="bold")
    for index, (rate, filled, attempted) in enumerate(
        zip(fill_rates, fills, attempts, strict=True)
    ):
        percentage = rate * 100.0
        inside = percentage >= 40.0
        axis.text(
            percentage - 0.8 if inside else percentage + 0.8,
            index,
            f"{rate * 100:.1f}%  ({filled:,}/{attempted:,})",
            va="center",
            ha="right" if inside else "left",
            fontsize=8,
            color="#FFFFFF" if inside else "#303A47",
            weight="bold" if inside else "normal",
        )
    _style_axis(axis)


def _plot_exits(axis: Axes, trades: pd.DataFrame) -> None:
    reasons = (
        trades.groupby(["profile_name", "exit_reason"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(PROFILE_NAMES)
    )
    ordered_reasons = [
        reason
        for reason in (
            "fixed_target_open",
            "fixed_target_touch",
            "fixed_target_trade_through",
            "dynamic_trail_gap",
            "dynamic_trail_touch",
            "timeout_3m",
            "timeout_180m",
        )
        if reason in reasons.columns
    ]
    palette = {
        "fixed_target_open": "#3D8BFF",
        "fixed_target_touch": "#76B4FF",
        "fixed_target_trade_through": "#A5CCFF",
        "dynamic_trail_gap": "#00A68A",
        "dynamic_trail_touch": "#66C8B8",
        "timeout_3m": "#F05B63",
        "timeout_180m": "#F39B72",
    }
    totals = reasons[ordered_reasons].sum(axis=1).to_numpy(dtype=np.float64)
    left = np.zeros(len(PROFILE_NAMES), dtype=np.float64)
    y = np.arange(len(PROFILE_NAMES))
    for reason in ordered_reasons:
        share = reasons[reason].to_numpy(dtype=np.float64) / totals * 100.0
        axis.barh(
            y,
            share,
            left=left,
            height=0.58,
            color=palette[reason],
            label=reason.replace("_", " "),
        )
        left += share
    axis.set_yticks(y, [PROFILE_LABELS[name] for name in PROFILE_NAMES])
    axis.invert_yaxis()
    axis.set_xlim(0.0, 100.0)
    axis.set_xlabel("Completed trades (%)", fontsize=9)
    axis.set_title("Exit-reason composition", loc="left", fontsize=12, weight="bold")
    axis.legend(
        frameon=False,
        fontsize=6.8,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.30),
    )
    _style_axis(axis)


def build_figure(inputs: PlotInputs) -> Figure:
    curves = _equity_curves(inputs.trades, inputs.summary)
    figure = plt.figure(figsize=(15, 10), constrained_layout=False, facecolor="#FFFFFF")
    grid = figure.add_gridspec(
        2,
        2,
        left=0.14,
        right=0.975,
        top=0.87,
        bottom=0.12,
        hspace=0.39,
        wspace=0.34,
    )
    _plot_equity(figure.add_subplot(grid[0, 0]), curves)
    _plot_monthly(figure.add_subplot(grid[0, 1]), inputs.monthly)
    _plot_fills(figure.add_subplot(grid[1, 0]), inputs.summary)
    _plot_exits(figure.add_subplot(grid[1, 1]), inputs.trades)
    figure.suptitle(
        "Low-Anchor Momentum · 15-Month Descriptive Backtest",
        x=0.14,
        y=0.965,
        ha="left",
        fontsize=19,
        weight="bold",
        color="#16202C",
    )
    figure.text(
        0.14,
        0.924,
        "Official Binance Spot 1m local archive · one global capital slot · "
        "21 bps round trip · April 2025–June 2026",
        ha="left",
        fontsize=10,
        color="#526171",
    )
    figure.text(
        0.5,
        0.035,
        "DESCRIPTIVE / CONSUMED EVIDENCE  ·  OPTIMISTIC OHLC TOUCH-FILL PROXY  ·  "
        "NO SUPPORTED PROFILE  ·  OPERATIONAL ACTION: NO_TRADE",
        ha="center",
        va="center",
        fontsize=10,
        weight="bold",
        color="#A52B32",
        bbox={
            "boxstyle": "round,pad=0.55",
            "facecolor": "#FFF2F2",
            "edgecolor": "#E5A3A6",
            "linewidth": 1.0,
        },
    )
    return figure


def generate_plot(run: Path, output: Path) -> dict[str, object]:
    inputs = _load_inputs(run)
    figure = build_figure(inputs)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        dpi=180,
        facecolor=figure.get_facecolor(),
        metadata={
            "Title": "Low-Anchor Momentum Descriptive Backtest",
            "Software": "quantbot research-only plot generator",
        },
    )
    plt.close(figure)
    if not output.is_file() or output.stat().st_size <= 0:
        raise RuntimeError("plot renderer did not produce a non-empty PNG")
    current_inputs = {
        "summary.json": _sha256_file(run / "summary.json"),
        "trades.csv": _sha256_file(run / "trades.csv"),
        "monthly.csv": _sha256_file(run / "monthly.csv"),
    }
    if current_inputs != inputs.input_sha256:
        raise RuntimeError("immutable plot inputs changed during rendering")
    return {
        "output": str(output),
        "output_sha256": _sha256_file(output),
        "input_sha256": inputs.input_sha256,
        "status": "DESCRIPTIVE_OHLC_PROXY_NO_TRADE_PLOT",
    }


def main() -> int:
    args = _parser().parse_args()
    result = generate_plot(args.run, args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

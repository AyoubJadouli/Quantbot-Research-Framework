#!/usr/bin/env python3
"""Render the immutable inverse-weakness backtest as a descriptive PNG."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "quantbot-matplotlib"),
)

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from scripts import generate_low_anchor_momentum_plot as base  # noqa: E402

DEFAULT_RUN = Path("labs/results/low-anchor-inverse/full-20260703-v1")
DEFAULT_OUTPUT = DEFAULT_RUN / "plots/low-anchor-inverse-backtest.png"
EXPECTED_STATUS = "NO_SUPPORTED_INVERSE_WEAKNESS_PROFILE"
EXPECTED_SELECTOR = "minimum_actual_120m_return_lowest_pair_tie"
EXPECTED_RANKING_TRANSFORM = "negate_actual_120m_return"
DISPLAY_EQUITY_FLOOR_PERCENT = 1e-14


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a descriptive long-only inverse-weakness OHLC-proxy "
            "NO_TRADE visualization from immutable result files."
        )
    )
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    return parser


def _load_inputs(run: Path) -> base.PlotInputs:
    paths = {
        "summary.json": run / "summary.json",
        "trades.csv": run / "trades.csv",
        "monthly.csv": run / "monthly.csv",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"immutable inverse plot input is missing: {path}")
    before = {name: base._sha256_file(path) for name, path in paths.items()}
    summary = base._mapping(
        json.loads(paths["summary.json"].read_text(encoding="utf-8")),
        "inverse summary",
    )
    if summary.get("status") != EXPECTED_STATUS:
        raise ValueError("plot requires the frozen rejected inverse full-run status")
    if (
        summary.get("strategy_kind") != "spot_safe_long_only_inverse_weakness"
        or summary.get("selector") != EXPECTED_SELECTOR
        or summary.get("ranking_transform") != EXPECTED_RANKING_TRANSFORM
    ):
        raise ValueError("inverse plot input lost its controlled selector identity")
    if (
        summary.get("operational_action") != "NO_TRADE"
        or summary.get("short_selling_allowed") is not False
        or summary.get("smoke") is not False
        or summary.get("evidence_eligible") is not True
    ):
        raise ValueError("inverse plot input lost its long-only NO_TRADE boundary")
    trades = pd.read_csv(paths["trades.csv"])
    monthly = pd.read_csv(paths["monthly.csv"])
    missing_trades = base.REQUIRED_TRADE_COLUMNS - set(trades.columns)
    missing_monthly = base.REQUIRED_MONTHLY_COLUMNS - set(monthly.columns)
    if missing_trades:
        raise ValueError(f"inverse trades.csv lacks columns: {sorted(missing_trades)}")
    if missing_monthly:
        raise ValueError(f"inverse monthly.csv lacks columns: {sorted(missing_monthly)}")
    base._validate_profiles(summary, trades, monthly)
    base._validate_numeric(trades, monthly)
    after = {name: base._sha256_file(path) for name, path in paths.items()}
    if after != before:
        raise RuntimeError("immutable inverse plot inputs changed while being read")
    return base.PlotInputs(
        summary=summary,
        trades=trades,
        monthly=monthly,
        input_sha256=before,
    )


def _plot_inverse_equity(
    axis: Axes,
    curves: Mapping[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]],
) -> None:
    for profile in base.PROFILE_NAMES:
        dates, raw_base, raw_stress = curves[profile]
        color = base.PROFILE_COLORS[profile]
        label = base.PROFILE_LABELS[profile]
        start = dates[0] - pd.Timedelta(minutes=1)
        x = dates.insert(0, start)
        base_equity = np.maximum(raw_base, DISPLAY_EQUITY_FLOOR_PERCENT)
        stress_equity = np.maximum(raw_stress, DISPLAY_EQUITY_FLOOR_PERCENT)
        axis.plot(
            x,
            np.insert(base_equity, 0, 100.0),
            color=color,
            linewidth=1.6,
            label=label,
        )
        axis.plot(
            x,
            np.insert(stress_equity, 0, 100.0),
            color=color,
            linewidth=1.0,
            linestyle="--",
            alpha=0.62,
        )
    axis.set_yscale("log")
    axis.set_ylim(DISPLAY_EQUITY_FLOOR_PERCENT / 2.0, 250.0)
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
    axis.text(
        0.99,
        0.90,
        f"display floor = {DISPLAY_EQUITY_FLOOR_PERCENT:.0e}%",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        color="#7A4650",
    )
    base._style_axis(axis)


def build_figure(inputs: base.PlotInputs) -> Figure:
    curves = base._equity_curves(inputs.trades, inputs.summary)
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
    _plot_inverse_equity(figure.add_subplot(grid[0, 0]), curves)
    base._plot_monthly(figure.add_subplot(grid[0, 1]), inputs.monthly)
    base._plot_fills(figure.add_subplot(grid[1, 0]), inputs.summary)
    base._plot_exits(figure.add_subplot(grid[1, 1]), inputs.trades)
    figure.suptitle(
        "Low-Anchor Inverse Weakness · 15-Month Descriptive Backtest",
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
        "Long-only Spot inverse · weakest 120m pair strictly below −0.5% · "
        "one global capital slot · 21 bps round trip",
        ha="left",
        fontsize=10,
        color="#526171",
    )
    figure.text(
        0.5,
        0.035,
        "DESCRIPTIVE / CONSUMED EVIDENCE  ·  LONG-ONLY INVERSE (NOT A SHORT)  ·  "
        "OPTIMISTIC OHLC TOUCH-FILL PROXY  ·  NO SUPPORTED PROFILE  ·  NO_TRADE",
        ha="center",
        va="center",
        fontsize=9.5,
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
            "Title": "Low-Anchor Inverse Weakness Descriptive Backtest",
            "Software": "quantbot research-only inverse plot generator",
        },
    )
    plt.close(figure)
    if not output.is_file() or output.stat().st_size <= 0:
        raise RuntimeError("inverse plot renderer did not produce a non-empty PNG")
    current_inputs = {
        "summary.json": base._sha256_file(run / "summary.json"),
        "trades.csv": base._sha256_file(run / "trades.csv"),
        "monthly.csv": base._sha256_file(run / "monthly.csv"),
    }
    if current_inputs != inputs.input_sha256:
        raise RuntimeError("immutable inverse plot inputs changed during rendering")
    return {
        "output": str(output),
        "output_sha256": base._sha256_file(output),
        "input_sha256": inputs.input_sha256,
        "status": "DESCRIPTIVE_LONG_ONLY_INVERSE_OHLC_PROXY_NO_TRADE_PLOT",
    }


def main() -> int:
    args = _parser().parse_args()
    result = generate_plot(args.run, args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

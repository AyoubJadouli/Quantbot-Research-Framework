"""Fail-closed empirical figures for the Quantbot manuscript.

Every plotted observation is loaded from a named research artifact.  The few hard-coded dates in
the chronology panel are experimental-contract metadata, not reconstructed performance values.
"""

from __future__ import annotations

import json
import math
import zipfile
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "latex-publication/figures"

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#7A5195"
SKY = "#56B4E9"
GRAY = "#6B7280"
LIGHT_GRAY = "#D1D5DB"
BLACK = "#202124"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.6,
        "savefig.transparent": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _path(relative: str) -> Path:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(f"required publication evidence is missing: {relative}")
    return path


def _load_json(relative: str) -> dict[str, Any]:
    with _path(relative).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {relative}")
    return value


def _load_csv(
    relative: str,
    required_columns: set[str],
    *,
    expected_rows: int | None = None,
) -> pd.DataFrame:
    frame = pd.read_csv(_path(relative))
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{relative} is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"refusing to plot empty evidence: {relative}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"{relative} has {len(frame)} rows; expected {expected_rows}")
    return frame


def _close(actual: float, expected: float, *, tolerance: float = 1.0e-6) -> None:
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"figure reconciliation failed: {actual=} {expected=}")


def _compound(values_bps: pd.Series | np.ndarray | list[float]) -> float:
    values = np.asarray(values_bps, dtype=float)
    return float(100.0 * np.prod(1.0 + values / 10_000.0))


def _panel(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.11,
        1.14,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
    )


def _save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def _date(value: str) -> float:
    return mdates.date2num(pd.Timestamp(value).to_pydatetime())


def _timeline_bar(
    ax: plt.Axes,
    y: float,
    start: str,
    end: str,
    *,
    color: str,
    label: str,
    hatch: str | None = None,
    text_color: str = BLACK,
) -> None:
    left = _date(start)
    width = _date(end) - left
    ax.barh(
        y,
        width,
        left=left,
        height=0.58,
        color=color,
        edgecolor="white" if hatch is None else RED,
        linewidth=0.8,
        hatch=hatch,
        zorder=2,
    )
    if width > 65:
        ax.text(
            left + width / 2.0,
            y,
            label,
            ha="center",
            va="center",
            fontsize=7.8,
            color=text_color,
            zorder=3,
        )


def plot_evidence_chronology() -> None:
    """Plot exact evidence-use periods and a zoom of the contested 2026 boundaries."""

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 6.2),
        gridspec_kw={"height_ratios": [1.15, 1.0]},
        constrained_layout=True,
    )
    ax, zoom = axes
    training = "#E5E7EB"
    selection = "#FDE68A"
    later = "#D8B4FE"
    frozen = "#A7F3D0"
    invalid = "#FECACA"

    # Long-horizon evidence map.  Dates are displayed on a true shared calendar axis.
    _timeline_bar(
        ax,
        3,
        "2021-06-01",
        "2022-10-01",
        color=training,
        label="source + trailing history",
    )
    _timeline_bar(
        ax,
        3,
        "2022-10-01",
        "2026-07-01",
        color=selection,
        label="45 consumed months; 240-policy trailing selector",
    )
    _timeline_bar(
        ax,
        2,
        "2021-06-01",
        "2023-10-01",
        color=training,
        label="fit history",
    )
    _timeline_bar(
        ax,
        2,
        "2023-10-01",
        "2025-07-01",
        color=selection,
        label="7 CV folds",
    )
    _timeline_bar(
        ax,
        2,
        "2025-07-01",
        "2026-07-01",
        color=later,
        label="evaluation: 7 cycles",
    )
    _timeline_bar(
        ax,
        1,
        "2025-03-03",
        "2026-04-01",
        color=training,
        label="fit",
    )
    _timeline_bar(
        ax,
        1,
        "2026-04-01",
        "2026-07-01",
        color=selection,
        label="selection",
    )
    _timeline_bar(ax, 1, "2026-07-01", "2026-07-13", color=later, label="")
    _timeline_bar(
        ax,
        0,
        "2025-03-01",
        "2026-01-01",
        color=training,
        label="history",
    )
    _timeline_bar(
        ax,
        0,
        "2026-01-01",
        "2026-04-01",
        color=selection,
        label="",
    )
    _timeline_bar(
        ax,
        0,
        "2026-04-01",
        "2026-07-01",
        color=ORANGE,
        label="946+",
    )
    _timeline_bar(ax, 0, "2026-07-01", "2026-07-20", color=frozen, label="")
    ax.set_yticks(
        [0, 1, 2, 3],
        ["Mandatory daily", "Local extrema", "Paired daily", "Rotation control"],
    )
    ax.set_xlim(_date("2021-05-01"), _date("2026-08-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Evidence chronology on a shared calendar scale")
    ax.grid(axis="y", visible=False)
    _panel(ax, "A")

    # Zoom reveals the short intervals that are compressed in the long-horizon panel.
    _timeline_bar(
        zoom,
        2,
        "2026-04-01",
        "2026-07-01",
        color=ORANGE,
        label="April--June: final refit + cross-family choice",
    )
    _timeline_bar(
        zoom,
        2,
        "2026-07-01",
        "2026-07-20",
        color=frozen,
        label="19 unchanged cycles",
    )
    zoom.axvline(_date("2026-07-08"), color=GREEN, linestyle="--", linewidth=1.2)
    zoom.text(
        _date("2026-07-08") + 0.8,
        2.2,
        "same model\nreloaded",
        color=GREEN,
        fontsize=8.0,
        va="top",
    )
    _timeline_bar(
        zoom,
        1,
        "2026-04-01",
        "2026-07-01",
        color=selection,
        label="validation selection",
    )
    _timeline_bar(
        zoom,
        1,
        "2026-07-01",
        "2026-07-13",
        color=later,
        label="",
    )
    zoom.text(
        _date("2026-07-01") + 1,
        1,
        "model-specific\nlater period",
        fontsize=8.0,
        va="center",
    )
    _timeline_bar(
        zoom,
        0,
        "2026-05-24",
        "2026-06-23 07:45",
        color=invalid,
        label="boundary-overlapped diagnostic",
        hatch="////",
    )
    zoom.text(
        (_date("2026-05-24") + _date("2026-06-23 07:45")) / 2,
        0,
        "invalid: prior exposure\nno purge; same-close entry",
        color=RED,
        fontsize=7.5,
        ha="center",
        va="center",
    )
    zoom.set_yticks([0, 1, 2], ["Archival One4All", "Local extrema", "Mandatory daily"])
    zoom.set_xlim(_date("2026-04-01"), _date("2026-07-21"))
    zoom.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    zoom.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    zoom.tick_params(axis="x", rotation=30)
    zoom.set_title("Zoom: selection reuse, later-period status, and invalidated boundaries")
    zoom.grid(axis="y", visible=False)
    _panel(zoom, "B")
    legend = [
        Patch(facecolor=training, label="fit/model history"),
        Patch(facecolor=selection, label="selection or consumed"),
        Patch(facecolor=later, label="model-specific later period"),
        Patch(facecolor=frozen, label="unchanged frozen specification"),
        Patch(facecolor=invalid, edgecolor=RED, hatch="////", label="invalidated diagnostic"),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncol=5, frameon=False)
    _save(fig, "evidence_chronology")


def _load_prospective(cost_bps: int) -> pd.DataFrame:
    required = {
        "decision_timestamp",
        "symbol",
        "entry_price",
        "realized_label_net_bps",
        "net_bps",
        "is_win",
        "cash_after",
    }
    first = _load_csv(
        f"labs/results/all4one-1m-july-prospective-20260709/trades_{cost_bps}bps.csv",
        required,
        expected_rows=7,
    )
    second = _load_csv(
        (f"labs/results/all4one-1m-july-prospective-extension-20260720/trades_{cost_bps}bps.csv"),
        required,
        expected_rows=12,
    )
    first["segment"] = "July 1--7"
    second["segment"] = "July 8--19"
    frame = pd.concat([first, second], ignore_index=True)
    frame["decision_timestamp"] = pd.to_datetime(frame["decision_timestamp"], utc=True)
    frame = frame.sort_values("decision_timestamp").reset_index(drop=True)
    expected = pd.date_range("2026-07-01 16:00:00+00:00", periods=19, freq="D")
    if not frame["decision_timestamp"].equals(pd.Series(expected, name="decision_timestamp")):
        raise AssertionError("prospective timestamps are not the expected consecutive UTC days")
    difference = frame["realized_label_net_bps"].astype(float) - frame["net_bps"].astype(float)
    _close(float(difference.min()), float(cost_bps - 20))
    _close(float(difference.max()), float(cost_bps - 20))
    return frame


def plot_prospective_july_dashboard() -> None:
    """Plot all nineteen frozen-specification July outcomes and continuous cost paths."""

    by_cost = {cost: _load_prospective(cost) for cost in (20, 31, 51)}
    primary = by_cost[31]
    for cost, frame in by_cost.items():
        if not frame["decision_timestamp"].equals(primary["decision_timestamp"]):
            raise AssertionError(f"timestamp mismatch at {cost} bps")
        if not frame["symbol"].equals(primary["symbol"]):
            raise AssertionError(f"symbol mismatch at {cost} bps")

    audit = _load_json("labs/results/paper-evidence-audit-20260720/summary.json")
    _close(
        (_compound(primary["net_bps"]) - 100.0) * 100.0,
        float(audit["prospective"]["compounded_return_bps"]),
    )

    fig = plt.figure(figsize=(7.2, 6.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.18], width_ratios=[1.0, 1.0, 0.72])
    equity_ax = fig.add_subplot(grid[0, :])
    return_ax = fig.add_subplot(grid[1, :2])
    symbol_ax = fig.add_subplot(grid[1, 2])

    styles = {
        20: (GREEN, "20 bps"),
        31: (BLUE, "31 bps (primary)"),
        51: (RED, "51 bps"),
    }
    initial_time = primary.loc[0, "decision_timestamp"] - pd.Timedelta(days=1)
    endpoints: dict[int, float] = {}
    for cost, frame in by_cost.items():
        cash = np.concatenate(
            [[100.0], 100.0 * np.cumprod(1.0 + frame["net_bps"].to_numpy(float) / 10_000.0)]
        )
        times = pd.DatetimeIndex([initial_time, *frame["decision_timestamp"].tolist()])
        color, label = styles[cost]
        equity_ax.step(times, cash, where="post", linewidth=2.0, color=color, label=label)
        endpoints[cost] = float(cash[-1])
        equity_ax.text(
            times[-1] + pd.Timedelta(hours=5),
            cash[-1],
            f"{cash[-1]:.2f}",
            color=color,
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    _close(endpoints[20], 95.2579, tolerance=1.0e-4)
    _close(endpoints[31], 93.2815, tolerance=1.0e-4)
    _close(endpoints[51], 89.7873, tolerance=1.0e-4)
    equity_ax.axvline(pd.Timestamp("2026-07-08 00:00:00+00:00"), color=BLACK, linestyle="--")
    equity_ax.text(
        pd.Timestamp("2026-07-08 04:00:00+00:00"),
        100.2,
        "unchanged extension begins",
        fontsize=8.0,
        va="bottom",
    )
    equity_ax.axhline(100.0, color=GRAY, linewidth=0.8)
    equity_ax.set_ylabel("Continuous paper equity (USDT)")
    equity_ax.set_title("Cost-stress paths recomputed continuously across both stored segments")
    equity_ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    equity_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    equity_ax.legend(frameon=False, ncol=3, loc="lower left")
    _panel(equity_ax, "A")

    values = primary["net_bps"].to_numpy(float)
    colors = np.where(values > 0.0, GREEN, RED)
    bars = return_ax.bar(primary["decision_timestamp"], values, width=0.72, color=colors, alpha=0.9)
    return_ax.axhline(0.0, color=BLACK, linewidth=0.9)
    mean_value = float(np.mean(values))
    return_ax.axhline(mean_value, color=BLUE, linestyle="--", linewidth=1.2)
    return_ax.text(
        primary["decision_timestamp"].iloc[0],
        mean_value - 4,
        f"mean {mean_value:.2f} bps",
        color=BLUE,
        fontsize=7.5,
        va="top",
    )
    return_ax.axvline(pd.Timestamp("2026-07-08 00:00:00+00:00"), color=BLACK, linestyle="--")
    for bar, symbol in zip(bars, primary["symbol"], strict=True):
        short = str(symbol).replace("USDT", "")
        height = float(bar.get_height())
        return_ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + (4 if height >= 0 else -4),
            short,
            ha="center",
            va="bottom" if height >= 0 else "top",
            rotation=90,
            fontsize=7.5,
        )
    return_ax.set_ylim(min(-155.0, float(values.min()) - 16), max(88.0, float(values.max()) + 16))
    return_ax.set_ylabel("Net cycle return at 31 bps")
    return_ax.set_title("All 19 cycles\n3 positive, 16 negative")
    return_ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    return_ax.xaxis.set_major_formatter(mdates.DateFormatter("%d"))
    return_ax.set_xlabel("July 2026 UTC decision day")
    _panel(return_ax, "B")

    attribution = (
        primary.assign(short=primary["symbol"].str.replace("USDT", "", regex=False))
        .groupby("short", as_index=False)
        .agg(
            summed_net_bps=("net_bps", "sum"),
            cycles=("net_bps", "size"),
            wins=("is_win", "sum"),
        )
        .sort_values("summed_net_bps")
    )
    attribution["display"] = attribution.apply(
        lambda row: f"{row['short']}  {int(row['cycles'])}/{int(row['wins'])}", axis=1
    )
    symbol_colors = np.where(attribution["summed_net_bps"] > 0.0, GREEN, RED)
    symbol_ax.barh(
        attribution["display"],
        attribution["summed_net_bps"],
        color=symbol_colors,
        alpha=0.9,
    )
    symbol_ax.axvline(0.0, color=BLACK, linewidth=0.9)
    for index, row in attribution.reset_index(drop=True).iterrows():
        value = float(row["summed_net_bps"])
        inside = abs(value) >= 55.0
        symbol_ax.text(
            value / 2.0 if inside else value + (5 if value >= 0 else -5),
            index,
            f"{value:+.0f}",
            va="center",
            ha="center" if inside else "left" if value >= 0 else "right",
            color="white" if inside else BLACK,
            fontsize=7.5,
            fontweight="bold" if inside else "normal",
        )
    symbol_ax.set_xlim(-370.0, 165.0)
    symbol_ax.set_xlabel("Summed net bps\n(attribution only)")
    symbol_ax.set_title("Symbol concentration\ncycles/wins")
    _panel(symbol_ax, "C")
    _save(fig, "prospective_july_dashboard")


def _break_even_cost(gross_bps: np.ndarray) -> float:
    """Return the uniform per-cycle cost whose compounded return is zero."""

    lower = float(np.min(gross_bps) - 100.0)
    upper = float(np.max(gross_bps) + 100.0)

    def objective(cost: float) -> float:
        return float(np.prod(1.0 + (gross_bps - cost) / 10_000.0) - 1.0)

    if objective(lower) * objective(upper) >= 0.0:
        raise AssertionError("unable to bracket compounded break-even cost")
    for _ in range(100):
        midpoint = (lower + upper) / 2.0
        if objective(midpoint) > 0.0:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def _extrema_points(summary: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    selected = str(summary["selected_model"])
    for model, metrics in summary["holdout_models"].items():
        paper = metrics["paper_31bps"]
        rows.append(
            {
                "model": model,
                "average_precision": float(metrics["average_precision"]),
                "gross_mean_bps": float(paper["mean_net_bps"]) + 31.0,
                "cycles": int(paper["trades"]),
                "selected": model == selected,
            }
        )
    frame = pd.DataFrame(rows)
    if len(frame) != 14 or frame["model"].nunique() != 14:
        raise AssertionError("expected exactly fourteen unique extrema models")
    if int(frame["selected"].sum()) != 1:
        raise AssertionError("expected one validation-selected extrema model")
    return frame


def _model_family(model: str) -> str:
    tabular = {
        "gaussian_causal_bayes",
        "hist_gradient_boosting",
        "logistic",
        "mlp",
        "random_forest",
        "weighted_linear_svm",
    }
    if model == "gru_feature_boosting":
        return "hybrid"
    return "tabular" if model in tabular else "sequence"


def _short_model(model: str) -> str:
    return {
        "attention_cnn_lstm": "Attn-CNN-LSTM",
        "hist_gradient_boosting": "HGB",
        "plr_attention_cnn_lstm": "PLR-Attn-CNN-LSTM",
    }.get(model, model.replace("_", " ").title())


def _plot_extrema_model_panel(
    ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    prevalence: float,
    direction: str,
) -> None:
    markers = {"tabular": "o", "sequence": "s", "hybrid": "D"}
    for family, marker in markers.items():
        subset = frame[frame["model"].map(_model_family) == family]
        ax.scatter(
            subset["average_precision"],
            subset["gross_mean_bps"],
            s=24.0 + 2.2 * subset["cycles"],
            marker=marker,
            facecolor=SKY if family == "tabular" else PURPLE if family == "sequence" else ORANGE,
            edgecolor="white",
            linewidth=0.7,
            alpha=0.82,
            label=family,
            zorder=3,
        )
    selected = frame.loc[frame["selected"]].iloc[0]
    ax.scatter(
        [selected["average_precision"]],
        [selected["gross_mean_bps"]],
        s=230,
        marker="*",
        facecolor=GREEN,
        edgecolor=BLACK,
        linewidth=0.9,
        zorder=5,
    )
    best_ap = frame.loc[frame["average_precision"].idxmax()]
    best_gross = frame.loc[frame["gross_mean_bps"].idxmax()]
    annotations = [
        (selected, "selected; gate failed", (5, -13)),
        (best_ap, f"best AP: {_short_model(str(best_ap['model']))}", (5, 5)),
    ]
    if best_gross["model"] not in {selected["model"], best_ap["model"]}:
        annotations.append(
            (best_gross, f"best gross: {_short_model(str(best_gross['model']))}", (5, 5))
        )
    for row, label, offset in annotations:
        ax.annotate(
            label,
            (float(row["average_precision"]), float(row["gross_mean_bps"])),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            arrowprops={"arrowstyle": "-", "color": GRAY, "linewidth": 0.6},
        )
    ax.axvline(prevalence, color=GRAY, linestyle=":", linewidth=1.1)
    ax.text(prevalence + 0.004, -22.5, f"prevalence {prevalence:.2%}", fontsize=7.5)
    for cost, color in ((21, GREEN), (31, BLUE), (51, RED)):
        ax.axhline(cost, color=color, linestyle="--", linewidth=0.8, alpha=0.85)
        ax.text(0.392, cost, f"{cost}", color=color, va="center", ha="right", fontsize=7.5)
    ax.axhline(0.0, color=BLACK, linewidth=0.8)
    ax.set_xlim(0.0, 0.40)
    ax.set_ylim(-25.0, 56.0)
    ax.set_xlabel("Later-period average precision")
    ylabel = "Mean gross cycle advantage (bps)"
    if direction == "maximum":
        ylabel = "Gross sell-to-cash/re-entry advantage (bps)"
    ax.set_ylabel(ylabel)
    ax.set_title(f"Local {direction}: all 14 models\nmarker area = cycle count")


def _selected_cost_path(
    directory: str,
    summary: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    trade_path = f"{directory}/selected-holdout-trades-31bps.csv"
    trades = _load_csv(trade_path, {"gross_bps", "net_bps"})
    gross = trades["gross_bps"].to_numpy(float)
    costs = np.asarray([0.0, 21.0, 31.0, 51.0])
    returns = np.asarray(
        [(100.0 * np.prod(1.0 + (gross - cost) / 10_000.0) - 100.0) * 100.0 for cost in costs]
    )
    for cost, observed in summary["selected_holdout_cost_stress"].items():
        position = int(np.where(costs == float(cost))[0][0])
        _close(returns[position], float(observed["compounded_return_bps"]))
    return costs, returns, _break_even_cost(gross)


def plot_local_extrema_dashboard() -> None:
    """Plot every local model plus selection-window and cost diagnostics."""

    minimum_directory = "labs/results/local-minima-model-comparison-20260714"
    maximum_directory = "labs/results/local-maxima-model-comparison-20260714"
    minimum = _load_json(f"{minimum_directory}/summary.json")
    maximum = _load_json(f"{maximum_directory}/summary.json")
    minimum_points = _extrema_points(minimum)
    maximum_points = _extrema_points(maximum)
    if minimum["selected_validation_gate_passed"] or maximum["selected_validation_gate_passed"]:
        raise AssertionError("local-extrema publication contract expects both gates to fail")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.4), constrained_layout=True)
    min_ax, max_ax, window_ax, cost_ax = axes.flat
    _plot_extrema_model_panel(
        min_ax,
        minimum_points,
        prevalence=146.0 / 10_293.0,
        direction="minimum",
    )
    _plot_extrema_model_panel(
        max_ax,
        maximum_points,
        prevalence=165.0 / 10_293.0,
        direction="maximum",
    )
    _panel(min_ax, "A")
    _panel(max_ax, "B")
    handles = [
        Line2D([], [], marker="o", linestyle="", color=SKY, label="tabular"),
        Line2D([], [], marker="s", linestyle="", color=PURPLE, label="sequence"),
        Line2D([], [], marker="D", linestyle="", color=ORANGE, label="hybrid"),
        Line2D([], [], marker="*", markersize=12, linestyle="", color=GREEN, label="selected"),
        Line2D([], [], marker="o", markersize=5, linestyle="", color=GRAY, label="10 cycles"),
        Line2D([], [], marker="o", markersize=10, linestyle="", color=GRAY, label="50 cycles"),
    ]
    min_ax.legend(handles=handles, frameon=False, ncol=2, loc="upper left")

    windows = np.asarray([30, 60, 120])
    min_window = {
        int(row["window_minutes"]): float(row["compounded_return_bps"])
        for row in minimum["window_scout"]
    }
    max_window = {
        int(row["window_minutes"]): float(row["compounded_return_bps"])
        for row in maximum["window_scout"]
    }
    x = np.arange(len(windows))
    width = 0.36
    min_bars = window_ax.bar(
        x - width / 2,
        [min_window[value] for value in windows],
        width,
        color=BLUE,
        label="minimum",
    )
    max_bars = window_ax.bar(
        x + width / 2,
        [max_window[value] for value in windows],
        width,
        color=ORANGE,
        label="maximum",
    )
    for bars in (min_bars, max_bars):
        for bar in bars:
            window_ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() / 2.0,
                f"{bar.get_height():,.0f}",
                rotation=90,
                ha="center",
                va="top",
                color="white",
                fontsize=8,
            )
    window_ax.axhline(0.0, color=BLACK, linewidth=0.8)
    window_ax.set_xticks(x, [f"{value} min" for value in windows])
    window_ax.set_ylabel("Validation compounded return (bps)")
    window_ax.set_title("Window scout: every gate failed\n120 minutes was least negative")
    window_ax.legend(frameon=False, ncol=2)
    _panel(window_ax, "C")

    min_costs, min_returns, min_break_even = _selected_cost_path(minimum_directory, minimum)
    max_costs, max_returns, max_break_even = _selected_cost_path(maximum_directory, maximum)
    _close(min_break_even, 10.9616076828, tolerance=1.0e-8)
    _close(max_break_even, 12.0690092565, tolerance=1.0e-8)
    cost_ax.plot(min_costs, min_returns, marker="o", linewidth=2, color=BLUE, label="minimum")
    cost_ax.plot(max_costs, max_returns, marker="s", linewidth=2, color=ORANGE, label="maximum")
    cost_ax.axhline(0.0, color=BLACK, linewidth=0.8)
    cost_ax.axvline(min_break_even, color=BLUE, linestyle=":", linewidth=1.0)
    cost_ax.axvline(max_break_even, color=ORANGE, linestyle=":", linewidth=1.0)
    cost_ax.annotate(
        f"break-even {min_break_even:.2f} bps",
        (min_break_even, 0),
        xytext=(18, 22),
        textcoords="offset points",
        fontsize=8,
        color=BLUE,
        arrowprops={"arrowstyle": "-", "color": BLUE, "linewidth": 0.7},
    )
    cost_ax.annotate(
        f"{max_break_even:.2f} bps",
        (max_break_even, 0),
        xytext=(34, -28),
        textcoords="offset points",
        fontsize=8,
        color=ORANGE,
        arrowprops={"arrowstyle": "-", "color": ORANGE, "linewidth": 0.7},
    )
    cost_ax.set_xticks(min_costs)
    cost_ax.set_xlabel("Uniform completed-cycle cost (bps)")
    cost_ax.set_ylabel("Later-period compounded return (bps)")
    cost_ax.set_title("Selected profiles: cost sensitivity\nbreak-even below 21-bps stress")
    cost_ax.legend(frameon=False)
    _panel(cost_ax, "D")
    _save(fig, "local_extrema_dashboard")


def _gurgul_buy_and_hold_path(cost_bps: float) -> pd.DataFrame:
    manifest_path = _path(
        "labs/results/gurgul-paired-daily-extrema-20260714-portable/source-manifest.json"
    )
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, list) or len(manifest) != 124:
        raise AssertionError("expected 124 Gurgul source-manifest entries")

    observations: list[pd.DataFrame] = []
    for item in manifest:
        archive_path = _path(str(item["path"]))
        digest = sha256(archive_path.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise AssertionError(f"source hash mismatch: {item['path']}")
        symbol = Path(str(item["path"])).name.split("-")[0]
        if symbol not in {"BTCUSDT", "ETHUSDT"}:
            raise AssertionError(f"unexpected Gurgul symbol: {symbol}")
        with zipfile.ZipFile(archive_path) as archive:
            members = [name for name in archive.namelist() if not name.endswith("/")]
            if len(members) != 1:
                raise AssertionError(f"expected one CSV member: {item['path']}")
            with archive.open(members[0]) as stream:
                part = pd.read_csv(
                    stream,
                    header=None,
                    usecols=[0, 1],
                    names=["raw_timestamp", "open"],
                )
        maximum_timestamp = int(part["raw_timestamp"].max())
        unit = "us" if maximum_timestamp > 10**14 else "ms"
        part["timestamp"] = pd.to_datetime(part["raw_timestamp"], unit=unit, utc=True)
        part["symbol"] = symbol
        observations.append(part[["timestamp", "symbol", "open"]])

    opens = pd.concat(observations, ignore_index=True)
    opens = opens.drop_duplicates(["timestamp", "symbol"], keep="last")
    opens = opens[
        (opens["timestamp"] >= pd.Timestamp("2025-07-01", tz="UTC"))
        & (opens["timestamp"] <= pd.Timestamp("2026-07-01", tz="UTC"))
    ]
    wide = opens.pivot(index="timestamp", columns="symbol", values="open").sort_index()
    if len(wide) != 366 or wide.isna().any().any():
        raise AssertionError("Gurgul benchmark requires 366 complete BTC/ETH daily opens")
    side_factor = 1.0 - cost_bps / 20_000.0
    units = {
        symbol: 50.0 * side_factor / float(wide[symbol].iloc[0])
        for symbol in ("BTCUSDT", "ETHUSDT")
    }
    equity = units["BTCUSDT"] * wide["BTCUSDT"] + units["ETHUSDT"] * wide["ETHUSDT"]
    equity.iloc[-1] *= side_factor
    return pd.DataFrame({"timestamp": wide.index, "equity": equity.to_numpy(float)})


def plot_paired_daily_dashboard() -> None:
    """Plot Gurgul profile selection, CV folds, holdout path, and every cycle."""

    directory = "labs/results/gurgul-paired-daily-extrema-20260714-portable"
    profiles = _load_csv(
        f"{directory}/cv-profile-comparison.csv",
        {
            "window_days",
            "family",
            "median_excess_vs_buy_hold_bps",
            "compounded_fold_return_bps",
            "cv_gate_passed",
        },
        expected_rows=15,
    )
    folds = _load_csv(
        f"{directory}/cv-folds.csv",
        {
            "window_days",
            "family",
            "fold",
            "threshold_calibration_passed",
            "strategy_return_bps",
            "buy_hold_return_bps",
        },
        expected_rows=105,
    )
    summary = _load_json(f"{directory}/summary.json")
    selected = profiles[
        (profiles["window_days"] == int(summary["selected_window_days"]))
        & (profiles["family"] == summary["selected_family"])
    ]
    if len(selected) != 1:
        raise AssertionError("unable to identify the unique selected Gurgul profile")
    selected_folds = folds[
        (folds["window_days"] == int(summary["selected_window_days"]))
        & (folds["family"] == summary["selected_family"])
    ].sort_values("fold")
    if len(selected_folds) != 7:
        raise AssertionError("expected seven selected-profile CV folds")

    required_daily = {"timestamp", "equity", "drawdown_bps"}
    daily = {
        cost: _load_csv(
            f"{directory}/holdout-daily-{cost}bps.csv",
            required_daily,
            expected_rows=366,
        )
        for cost in (21, 31, 51)
    }
    for frame in daily.values():
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    events = _load_csv(
        f"{directory}/holdout-events-31bps.csv",
        {"timestamp", "symbol", "action", "cycle_net_bps", "reason"},
        expected_rows=14,
    )
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    completed = events[events["action"] == "SELL"].sort_values("timestamp").reset_index(drop=True)
    if len(completed) != 7 or int(completed["cycle_net_bps"].notna().sum()) != 7:
        raise AssertionError("expected seven completed Gurgul cycles")
    benchmark = _gurgul_buy_and_hold_path(31.0)
    expected_benchmark = float(summary["holdout_buy_and_hold_by_cost"]["31.0"]["final_equity"])
    _close(float(benchmark["equity"].iloc[-1]), expected_benchmark)
    _close(
        float(daily[31]["equity"].iloc[-1]),
        float(summary["holdout_by_cost"]["31.0"]["final_equity"]),
    )

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.8), constrained_layout=True)
    profile_ax, fold_ax, equity_ax, cycle_ax = axes.flat

    families = sorted(profiles["family"].unique())
    colors = dict(zip(families, [BLUE, ORANGE, GREEN, PURPLE, RED], strict=True))
    markers = {7: "o", 14: "s", 21: "^"}
    for family in families:
        for window, marker in markers.items():
            subset = profiles[(profiles["family"] == family) & (profiles["window_days"] == window)]
            profile_ax.scatter(
                subset["median_excess_vs_buy_hold_bps"] / 100.0,
                subset["compounded_fold_return_bps"] / 100.0,
                color=colors[family],
                marker=marker,
                s=62,
                edgecolor="white",
                linewidth=0.6,
                alpha=0.85,
            )
    selected_row = selected.iloc[0]
    profile_ax.scatter(
        [float(selected_row["median_excess_vs_buy_hold_bps"]) / 100.0],
        [float(selected_row["compounded_fold_return_bps"]) / 100.0],
        marker="*",
        s=230,
        facecolor=GREEN,
        edgecolor=BLACK,
        linewidth=0.9,
        zorder=5,
    )
    profile_ax.annotate(
        "selected 14-day HGB\n+73.93% compounded; -18.60 pp median excess",
        (
            float(selected_row["median_excess_vs_buy_hold_bps"]) / 100.0,
            float(selected_row["compounded_fold_return_bps"]) / 100.0,
        ),
        xytext=(8, -32),
        textcoords="offset points",
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": GRAY, "linewidth": 0.7},
    )
    profile_ax.axvline(0.0, color=BLACK, linewidth=0.8)
    profile_ax.axhline(0.0, color=BLACK, linewidth=0.8)
    profile_ax.set_xlabel("Median fold excess vs equal-weight buy-and-hold (pp)")
    profile_ax.set_ylabel("Compounded seven-fold strategy return (%)")
    profile_ax.set_title(
        "All 15 CV profiles\nabsolute-return selection did not imply excess return"
    )
    family_handles = [
        Line2D([], [], marker="o", linestyle="", color=colors[name], label=name.replace("_", " "))
        for name in families
    ]
    window_handles = [
        Line2D([], [], marker=marker, linestyle="", color=GRAY, label=f"{window} days")
        for window, marker in markers.items()
    ]
    profile_ax.legend(
        handles=family_handles + window_handles,
        frameon=False,
        ncol=4,
        fontsize=7.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
    )
    _panel(profile_ax, "A")

    x = selected_folds["fold"].to_numpy(int)
    strategy = selected_folds["strategy_return_bps"].to_numpy(float) / 100.0
    holding = selected_folds["buy_hold_return_bps"].to_numpy(float) / 100.0
    for fold, left, right in zip(x, strategy, holding, strict=True):
        fold_ax.plot([fold, fold], [left, right], color=LIGHT_GRAY, linewidth=2.0, zorder=1)
    fold_ax.scatter(x, strategy, marker="o", color=BLUE, s=55, label="strategy", zorder=3)
    fold_ax.scatter(x, holding, marker="s", color=ORANGE, s=55, label="buy-and-hold", zorder=3)
    failed = selected_folds[~selected_folds["threshold_calibration_passed"].astype(bool)]
    fold_ax.scatter(
        failed["fold"],
        failed["strategy_return_bps"] / 100.0,
        marker="o",
        facecolor="none",
        edgecolor=RED,
        linewidth=2,
        s=115,
        label="threshold calibration failed",
        zorder=4,
    )
    fold_ax.axhline(0.0, color=BLACK, linewidth=0.8)
    fold_ax.set_xticks(x)
    fold_ax.set_xlabel("Expanding CV fold")
    fold_ax.set_ylabel("Fold return (%)")
    fold_ax.set_title("Selected profile across seven folds\n6 positive absolute; 3 positive excess")
    fold_ax.legend(frameon=False, fontsize=7.5)
    _panel(fold_ax, "B")

    lower = np.minimum(daily[21]["equity"].to_numpy(float), daily[51]["equity"].to_numpy(float))
    upper = np.maximum(daily[21]["equity"].to_numpy(float), daily[51]["equity"].to_numpy(float))
    equity_ax.fill_between(
        daily[31]["timestamp"],
        lower,
        upper,
        color=SKY,
        alpha=0.25,
        label="21--51 bps strategy envelope",
    )
    equity_ax.plot(
        daily[31]["timestamp"],
        daily[31]["equity"],
        color=BLUE,
        linewidth=2.0,
        label="paired-extrema strategy (31 bps)",
    )
    equity_ax.plot(
        benchmark["timestamp"],
        benchmark["equity"],
        color=ORANGE,
        linewidth=1.8,
        label="equal-weight BTC/ETH hold (31 bps)",
    )
    equity_by_day = daily[31].set_index("timestamp")["equity"]
    for symbol, color in (("BTCUSDT", BLUE), ("ETHUSDT", PURPLE)):
        for action, marker in (("BUY", "^"), ("SELL", "v")):
            subset = events[(events["symbol"] == symbol) & (events["action"] == action)]
            y_values = [float(equity_by_day.loc[timestamp]) for timestamp in subset["timestamp"]]
            equity_ax.scatter(
                subset["timestamp"],
                y_values,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                s=48,
                zorder=4,
            )
    equity_ax.axhline(100.0, color=GRAY, linewidth=0.8)
    equity_ax.set_ylabel("Paper equity (USDT)")
    equity_ax.set_title("One-year model-specific evaluation\nfees are not the main failure")
    equity_ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    equity_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    equity_ax.legend(frameon=False, fontsize=7.5)
    equity_ax.text(
        0.02,
        0.03,
        "▲/▼ = buy/sell\nblue = BTC; purple = ETH",
        transform=equity_ax.transAxes,
        fontsize=7.5,
        bbox={"facecolor": "white", "edgecolor": LIGHT_GRAY, "alpha": 0.85, "pad": 2.0},
    )
    equity_ax.text(
        pd.Timestamp("2026-07-01", tz="UTC"),
        float(daily[31]["equity"].iloc[-1]),
        f"  strategy {float(daily[31]['equity'].iloc[-1]):.2f}",
        fontsize=7.5,
        color=BLUE,
        va="center",
    )
    _panel(equity_ax, "C")

    cycle_values = completed["cycle_net_bps"].to_numpy(float) / 100.0
    cycle_colors = [BLUE if symbol == "BTCUSDT" else PURPLE for symbol in completed["symbol"]]
    cycle_bars = cycle_ax.bar(np.arange(1, 8), cycle_values, color=cycle_colors, alpha=0.9)
    for bar, reason, value in zip(
        cycle_bars,
        completed["reason"],
        cycle_values,
        strict=True,
    ):
        if reason == "terminal":
            bar.set_hatch("////")
            bar.set_edgecolor(BLACK)
        cycle_ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + (0.8 if value >= 0 else -0.8),
            f"{value:+.1f}%",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=7.5,
        )
    cycle_ax.axhline(0.0, color=BLACK, linewidth=0.8)
    cycle_ax.set_xticks(np.arange(1, 8))
    cycle_ax.set_xlabel("Completed cycle (chronological)")
    cycle_ax.set_ylabel("Net sleeve return (%)")
    cycle_ax.set_title("All seven completed cycles\n1 winner, 6 losses; hatching = terminal exit")
    cycle_ax.legend(
        handles=[
            Patch(facecolor=BLUE, label="BTC"),
            Patch(facecolor=PURPLE, label="ETH"),
            Patch(facecolor="white", edgecolor=BLACK, hatch="////", label="terminal exit"),
        ],
        frameon=False,
        ncol=3,
        fontsize=7.5,
    )
    _panel(cycle_ax, "D")
    _save(fig, "paired_daily_dashboard")


def _leave_one_month_out(monthly_returns_bps: np.ndarray) -> np.ndarray:
    values = np.asarray(monthly_returns_bps, dtype=float)
    return np.asarray(
        [100.0 * np.prod(1.0 + np.delete(values, index) / 10_000.0) for index in range(len(values))]
    )


def plot_rotation_control_dashboard() -> None:
    """Plot the positive historical rotation control and its concentration failure."""

    directory = "labs/results/robust-regime-rotation/consumed-5y-20260705-v3"
    daily = _load_csv(
        f"{directory}/daily-equity.csv",
        {"strategy_id", "round_trip_cost_bps", "timestamp", "equity", "drawdown_bps"},
        expected_rows=20_550,
    )
    monthly = _load_csv(
        f"{directory}/monthly-returns.csv",
        {"strategy_id", "round_trip_cost_bps", "month", "net_return_bps"},
        expected_rows=675,
    )
    scenario = _load_csv(
        f"{directory}/scenario-summary.csv",
        {
            "strategy_id",
            "round_trip_cost_bps",
            "ending_equity",
            "maximum_drawdown_bps",
            "months",
        },
        expected_rows=15,
    )
    summary = _load_json(f"{directory}/summary.json")
    strategy_ids = ["guard12_baseline", "guard12_cap2", "equal_weight_hold", "no_trade"]
    primary_daily = daily[
        (daily["round_trip_cost_bps"] == 31.0) & daily["strategy_id"].isin(strategy_ids)
    ].copy()
    primary_daily["timestamp"] = pd.to_datetime(primary_daily["timestamp"], utc=True)
    for strategy_id in strategy_ids:
        count = int((primary_daily["strategy_id"] == strategy_id).sum())
        if count != 1_370:
            raise AssertionError(f"{strategy_id} has {count} daily observations; expected 1370")

    labels = {
        "guard12_baseline": "guarded baseline",
        "guard12_cap2": "two-asset cap",
        "equal_weight_hold": "equal-weight hold",
        "no_trade": "no trade",
    }
    colors = {
        "guard12_baseline": BLUE,
        "guard12_cap2": GREEN,
        "equal_weight_hold": ORANGE,
        "no_trade": GRAY,
    }
    expected_endpoints = {
        "guard12_baseline": 413.0138772906575,
        "guard12_cap2": 350.2179622859372,
        "equal_weight_hold": 178.69028926240296,
        "no_trade": 100.0,
    }
    for strategy_id, expected in expected_endpoints.items():
        frame = primary_daily[primary_daily["strategy_id"] == strategy_id].sort_values("timestamp")
        scenario_row = scenario[
            (scenario["round_trip_cost_bps"] == 31.0) & (scenario["strategy_id"] == strategy_id)
        ]
        if len(scenario_row) != 1:
            raise AssertionError(f"missing unique 31-bps scenario summary for {strategy_id}")
        _close(float(frame["equity"].iloc[-1]), float(scenario_row.iloc[0]["ending_equity"]))
        _close(float(frame["equity"].iloc[-1]), expected)

    primary_monthly = monthly[
        (monthly["round_trip_cost_bps"] == 31.0)
        & monthly["strategy_id"].isin(["guard12_baseline", "guard12_cap2"])
    ].copy()
    primary_monthly["month"] = pd.to_datetime(primary_monthly["month"], utc=True)
    month_frames: dict[str, pd.DataFrame] = {}
    for strategy_id in ("guard12_baseline", "guard12_cap2"):
        frame = primary_monthly[primary_monthly["strategy_id"] == strategy_id].sort_values("month")
        if len(frame) != 45:
            raise AssertionError(f"{strategy_id} must have 45 monthly returns")
        month_frames[strategy_id] = frame.reset_index(drop=True)
    if not month_frames["guard12_baseline"]["month"].equals(month_frames["guard12_cap2"]["month"]):
        raise AssertionError("rotation control monthly calendars differ")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.4), constrained_layout=True)
    equity_ax, drawdown_ax, monthly_ax, leaveout_ax = axes.flat

    for strategy_id in strategy_ids:
        frame = primary_daily[primary_daily["strategy_id"] == strategy_id].sort_values("timestamp")
        equity_ax.plot(
            frame["timestamp"],
            frame["equity"],
            color=colors[strategy_id],
            linewidth=2.0 if strategy_id in {"guard12_baseline", "guard12_cap2"} else 1.4,
            label=f"{labels[strategy_id]} ({float(frame['equity'].iloc[-1]):.2f})",
        )
    equity_ax.axhline(100.0, color=GRAY, linewidth=0.8)
    equity_ax.set_ylabel("Historical simulated equity (USDT)")
    equity_ax.set_title("Consumed 45-month control at 31 bps\nendpoints in legend")
    equity_ax.xaxis.set_major_locator(mdates.YearLocator())
    equity_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    equity_ax.legend(frameon=False, fontsize=7.5)
    _panel(equity_ax, "A")

    for strategy_id in ("guard12_baseline", "guard12_cap2"):
        frame = primary_daily[primary_daily["strategy_id"] == strategy_id].sort_values("timestamp")
        drawdown_ax.fill_between(
            frame["timestamp"],
            frame["drawdown_bps"] / 100.0,
            0.0,
            color=colors[strategy_id],
            alpha=0.20,
        )
        drawdown_ax.plot(
            frame["timestamp"],
            frame["drawdown_bps"] / 100.0,
            color=colors[strategy_id],
            linewidth=1.3,
            label=labels[strategy_id],
        )
    drawdown_ax.axhline(0.0, color=BLACK, linewidth=0.8)
    drawdown_ax.set_ylabel("Drawdown from running peak (%)")
    drawdown_ax.set_title("Large path risk remains\n-48.38% baseline; -38.69% cap")
    drawdown_ax.xaxis.set_major_locator(mdates.YearLocator())
    drawdown_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    drawdown_ax.legend(frameon=False)
    _panel(drawdown_ax, "B")

    months = month_frames["guard12_baseline"]["month"]
    baseline_returns = month_frames["guard12_baseline"]["net_return_bps"].to_numpy(float) / 100.0
    cap_returns = month_frames["guard12_cap2"]["net_return_bps"].to_numpy(float) / 100.0
    for timestamp, baseline_value, cap_value in zip(
        months,
        baseline_returns,
        cap_returns,
        strict=True,
    ):
        monthly_ax.plot(
            [timestamp, timestamp],
            [baseline_value, cap_value],
            color=LIGHT_GRAY,
            linewidth=1.2,
            zorder=1,
        )
    monthly_ax.scatter(months, baseline_returns, color=BLUE, s=25, label="baseline", zorder=3)
    monthly_ax.scatter(months, cap_returns, color=GREEN, marker="s", s=25, label="cap", zorder=3)
    november = pd.Timestamp("2024-11-30", tz="UTC")
    november_index = int(np.where(months == november)[0][0])
    _close(float(baseline_returns[november_index]), 160.42224696857195, tolerance=1.0e-9)
    monthly_ax.scatter(
        [november, november],
        [baseline_returns[november_index], cap_returns[november_index]],
        marker="*",
        s=160,
        color=[BLUE, GREEN],
        edgecolor=BLACK,
        linewidth=0.7,
        zorder=5,
    )
    monthly_ax.annotate(
        "Nov 2024: +160.42% baseline\n+90.95% capped",
        (november, baseline_returns[november_index]),
        xytext=(12, -28),
        textcoords="offset points",
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": GRAY, "linewidth": 0.7},
    )
    monthly_ax.axhline(0.0, color=BLACK, linewidth=0.8)
    monthly_ax.set_yscale("symlog", linthresh=10.0)
    monthly_ax.set_yticks([-40, -20, -10, 0, 10, 20, 50, 100, 160])
    monthly_ax.set_yticklabels(["-40", "-20", "-10", "0", "10", "20", "50", "100", "160"])
    monthly_ax.set_ylabel("Monthly net return (%) -- symmetric-log scale")
    monthly_ax.set_title("Paired monthly outcomes\none dominant winning month")
    monthly_ax.xaxis.set_major_locator(mdates.YearLocator())
    monthly_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    monthly_ax.legend(frameon=False, loc="lower right")
    _panel(monthly_ax, "C")

    baseline_leaveout = _leave_one_month_out(
        month_frames["guard12_baseline"]["net_return_bps"].to_numpy(float)
    )
    cap_leaveout = _leave_one_month_out(
        month_frames["guard12_cap2"]["net_return_bps"].to_numpy(float)
    )
    _close(float(baseline_leaveout.min()), 158.59393047188487)
    _close(float(cap_leaveout.min()), 183.40424717835216)
    leaveout_ax.plot(
        months, baseline_leaveout, color=BLUE, marker="o", markersize=3, label="baseline"
    )
    leaveout_ax.plot(months, cap_leaveout, color=GREEN, marker="s", markersize=3, label="cap")
    leaveout_ax.scatter(
        [november, november],
        [baseline_leaveout[november_index], cap_leaveout[november_index]],
        marker="*",
        s=130,
        color=[BLUE, GREEN],
        edgecolor=BLACK,
        linewidth=0.6,
        zorder=4,
    )
    leaveout_ax.annotate(
        "remove Nov 2024\n158.59 / 183.40",
        (november, baseline_leaveout[november_index]),
        xytext=(12, 5),
        textcoords="offset points",
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": GRAY, "linewidth": 0.7},
    )
    diagnostics = summary["profile_diagnostics"]
    baseline_share = 100.0 * float(
        diagnostics["guard12_baseline@31bps"]["largest_winning_month_log_gain_share"]
    )
    cap_share = 100.0 * float(
        diagnostics["guard12_cap2@31bps"]["largest_winning_month_log_gain_share"]
    )
    leaveout_ax.text(
        0.02,
        0.94,
        f"largest-month log-gain share\n{baseline_share:.2f}% / {cap_share:.2f}%",
        transform=leaveout_ax.transAxes,
        va="top",
        fontsize=8,
    )
    leaveout_ax.axhline(100.0, color=GRAY, linewidth=0.8)
    leaveout_ax.set_ylabel("Terminal equity after omitting one month")
    leaveout_ax.set_title("Leave-one-month-out wealth\npositive but concentration-sensitive")
    leaveout_ax.xaxis.set_major_locator(mdates.YearLocator())
    leaveout_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    leaveout_ax.legend(frameon=False, loc="upper right")
    _panel(leaveout_ax, "D")
    _save(fig, "rotation_control_dashboard")

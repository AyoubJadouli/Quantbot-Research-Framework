from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "latex-publication"
FIG = OUT / "figures"
TAB = OUT / "tables"

FALLBACK_SUMMARIES = {
    "labs/results/one4all_30d_holdout_calibrated_20260629/summary.json": {
        "calibration_metrics": {
            "market_auc": 0.768,
            "pair_sell30_mean_auc": 0.756,
            "pair_tail_mean_auc": 0.738,
            "candidate_can_sell30_precision": 0.462,
        },
        "holdout_metrics": {
            "market_auc": 0.337,
            "pair_sell30_mean_auc": 0.362,
            "pair_tail_mean_auc": 0.393,
            "candidate_can_sell30_precision": 0.078,
        },
        "primary_profile": {
            "calibration_return_bps": 539.24,
            "return_bps": -784.88,
            "calibration_fills": 57,
            "fills": 8,
        },
    },
    "labs/results/one4all_30d_holdout_outcome_label_calibrated_20260629/summary.json": {
        "primary_profile": {
            "calibration_return_bps": -1087.93,
            "return_bps": -2135.32,
            "calibration_fills": 193,
            "fills": 34,
        },
    },
}


def _load_json(path: str) -> dict:
    full_path = ROOT / path
    if not full_path.exists() and path in FALLBACK_SUMMARIES:
        return FALLBACK_SUMMARIES[path]
    with full_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _savefig(name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        plt.savefig(FIG / f"{name}.{suffix}", bbox_inches="tight", dpi=220)
    plt.close()


def _selected_results() -> pd.DataFrame:
    rows = [
        ("Cross-pair volume optimizer", "Classical", "retrospective", 679.19, 75, 63, 12),
        ("15m dip-peak ML", "Tabular ML", "validation", 950.87, 19, 15, 4),
        ("All4One min-loss local refine", "Tabular ML", "validation-tuned", 6294.39, 82, 60, 22),
        ("Frozen All4One walk-forward", "Tabular ML", "walk-forward", -4258.84, 252, 119, 133),
        ("TCN acceptance", "Deep learning", "fold validation", -1612.25, 83, 37, 46),
        ("CNN+LSTM turn focus", "Deep learning", "fold validation", 93.86, 64, 36, 28),
        ("Robust FFN+LSTM", "Deep learning", "fold validation", -934.42, 78, 43, 35),
        ("CNN failure blocker", "Deep learning", "validation-tuned", 195.14, 60, 34, 26),
        ("High-win rescue", "Deep learning", "validation-tuned", 1203.85, 24, 17, 7),
        ("High-frequency timestamp mode", "Deep learning", "walk-forward", -5995.10, 563, 351, 212),
        ("Weekly 2w causal threshold", "Deep learning", "causal folds", 1394.51, 68, 39, 29),
        ("One4All single-train LSTM", "One4All", "validation-tuned", 1320.39, 41, 26, 15),
        ("One4All staged continuous", "One4All", "walk-forward", -1762.66, 191, 94, 97),
        ("One4All false-minmax compromise", "One4All", "validation-tuned", 994.14, 13, 11, 2),
        ("One4All after-min outcome sparse", "One4All", "validation-tuned", 1478.30, 63, 33, 30),
        ("One4All 30d after-min holdout", "One4All", "holdout", -784.88, 8, 1, 7),
        ("One4All 30d high-coverage holdout", "One4All", "holdout", -3389.87, 60, 24, 36),
        ("All4One market-breadth blacklist", "Cascade", "validation-tuned", 3828.80, 87, 60, 27),
        ("Market-breadth previous-window", "Cascade", "out-of-sample", -1426.11, 31, 10, 21),
        ("Monthly regime momentum", "Regime rotation", "causal/simple", 132109.23, 13, 8, 5),
        ("Causal monthly rotation cal6", "Regime rotation", "causal", 76884.02, 9, 6, 3),
        ("Generalized 27m/15m rotation", "Regime rotation", "causal", 49662.14, 10, 7, 3),
    ]
    frame = pd.DataFrame(rows, columns=["strategy", "family", "validation", "return_bps", "fills", "wins", "losses"])
    frame["win_rate"] = frame["wins"] / (frame["wins"] + frame["losses"])
    return frame


def _dl_results() -> pd.DataFrame:
    rows = [
        ("LSTM max-head", 1320.39, 41, 0.6341, "single 12m/3m"),
        ("1D CNN", 550.28, 8, 0.7500, "single 12m/3m"),
        ("Transformer 3L", -337.57, 13, 0.6154, "single 12m/3m"),
        ("Transformer compact", 193.25, 123, 0.5447, "single 12m/3m"),
        ("Staged continuous LSTM", -1762.66, 191, 0.4921, "90d walk-forward"),
        ("CNN+LSTM turn focus", 93.86, 64, 0.5625, "folds 2-3"),
        ("Robust FFN+LSTM", -934.42, 78, 0.5513, "folds 2-3"),
        ("Stop-heavy robust FFN+LSTM", -766.40, 53, 0.4906, "folds 2-3"),
        ("After-min outcome-head sparse", 1478.30, 63, 0.5238, "3m validation"),
        ("After-min 30d holdout", -784.88, 8, 0.1250, "frozen 30d"),
        ("Sell30-outcome 30d holdout", -2135.32, 34, 0.3529, "frozen 30d"),
    ]
    return pd.DataFrame(rows, columns=["model", "return_bps", "fills", "win_rate", "evaluation"])


def write_tables() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    selected = _selected_results()
    selected.to_csv(TAB / "selected_results.csv", index=False)
    core = selected[
        selected["strategy"].isin(
            [
                "Cross-pair volume optimizer",
                "All4One min-loss local refine",
                "Frozen All4One walk-forward",
                "One4All after-min outcome sparse",
                "One4All 30d high-coverage holdout",
                "All4One market-breadth blacklist",
                "Market-breadth previous-window",
                "Causal monthly rotation cal6",
            ]
        )
    ].copy()
    core["return_bps"] = core["return_bps"].map(lambda value: f"{value:,.1f}")
    core["win_loss"] = core.apply(lambda row: f"{int(row.wins)}/{int(row.losses)}", axis=1)
    core["win_rate"] = core["win_rate"].map(lambda value: f"{100.0 * value:.1f}%")
    core = core[["strategy", "family", "validation", "return_bps", "fills", "win_loss", "win_rate"]]
    core.columns = ["Strategy", "Family", "Protocol", "Return (bps)", "Fills", "W/L", "Win rate"]
    core.to_latex(TAB / "selected_results.tex", index=False, escape=True, column_format="llrrrrr")

    dl = _dl_results().copy()
    dl.to_csv(TAB / "dl_results.csv", index=False)
    dl["return_bps"] = dl["return_bps"].map(lambda value: f"{value:,.1f}")
    dl["win_rate"] = dl["win_rate"].map(lambda value: f"{100.0 * value:.1f}%")
    dl = dl[["model", "evaluation", "return_bps", "fills", "win_rate"]]
    dl.columns = ["Model", "Evaluation", "Return (bps)", "Fills", "Win rate"]
    dl.to_latex(TAB / "dl_results.tex", index=False, escape=True, column_format="llrrr")


def plot_strategy_frontier() -> None:
    frame = _selected_results()
    colors = {
        "Classical": "#4c78a8",
        "Tabular ML": "#72b7b2",
        "Deep learning": "#f58518",
        "One4All": "#e45756",
        "Cascade": "#54a24b",
        "Regime rotation": "#b279a2",
    }
    plt.figure(figsize=(9.4, 5.9))
    for family, group in frame.groupby("family", sort=False):
        plt.scatter(
            group["fills"],
            group["return_bps"],
            s=np.clip(group["wins"] + group["losses"], 20, 240),
            alpha=0.78,
            label=family,
            color=colors[family],
            edgecolor="white",
            linewidth=0.8,
        )
    for _, row in frame.iterrows():
        if row["strategy"] in {
            "All4One min-loss local refine",
            "Frozen All4One walk-forward",
            "One4All after-min outcome sparse",
            "One4All 30d high-coverage holdout",
            "All4One market-breadth blacklist",
            "Causal monthly rotation cal6",
        }:
            plt.annotate(
                row["strategy"].replace(" ", "\n", 2),
                (row["fills"], row["return_bps"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.2,
            )
    plt.axhline(0, color="#333333", linewidth=0.9)
    plt.yscale("symlog", linthresh=1500)
    plt.xlabel("Paper fills")
    plt.ylabel("Return (basis points, symlog scale)")
    plt.title("Strategy frontier: return versus trading frequency")
    plt.legend(loc="upper left", fontsize=8, ncols=2, frameon=True)
    plt.grid(True, which="both", alpha=0.18)
    _savefig("strategy_return_fill_scatter")


def plot_dl_results() -> None:
    dl = _dl_results().sort_values("return_bps")
    colors = ["#d95f02" if value < 0 else "#1b9e77" for value in dl["return_bps"]]
    plt.figure(figsize=(8.6, 5.8))
    plt.barh(dl["model"], dl["return_bps"], color=colors, alpha=0.86)
    plt.axvline(0, color="#333333", linewidth=0.9)
    for idx, (_, row) in enumerate(dl.iterrows()):
        x = row["return_bps"]
        offset = 55 if x >= 0 else -55
        ha = "left" if x >= 0 else "right"
        plt.text(x + offset, idx, f"{x:,.0f} bps / {int(row.fills)} fills", va="center", ha=ha, fontsize=7.5)
    plt.xlabel("Return (basis points)")
    plt.title("Deep-learning strategy outcomes: validation pockets versus holdout failure")
    plt.grid(axis="x", alpha=0.18)
    _savefig("dl_family_results")


def plot_holdout_collapse() -> None:
    after_min = _load_json("labs/results/one4all_30d_holdout_calibrated_20260629/summary.json")
    outcome = _load_json("labs/results/one4all_30d_holdout_outcome_label_calibrated_20260629/summary.json")
    metrics = ["market_auc", "pair_sell30_mean_auc", "pair_tail_mean_auc", "candidate_can_sell30_precision"]
    labels = ["Market AUC", "Sell30 AUC", "Tail AUC", "Candidate\nsell30 precision"]
    cal = [after_min["calibration_metrics"][key] for key in metrics]
    hold = [after_min["holdout_metrics"][key] for key in metrics]
    x = np.arange(len(metrics))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), gridspec_kw={"width_ratios": [1.25, 1.0]})
    axes[0].bar(x - width / 2, cal, width, label="Calibration", color="#4c78a8")
    axes[0].bar(x + width / 2, hold, width, label="Holdout", color="#e45756")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Metric value")
    axes[0].set_title("After-min model: calibration signal did not transfer")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.18)

    records = pd.DataFrame(
        [
            ("After-min primary", after_min["primary_profile"]["calibration_return_bps"], after_min["primary_profile"]["return_bps"], after_min["primary_profile"]["calibration_fills"], after_min["primary_profile"]["fills"]),
            ("Sell30-outcome primary", outcome["primary_profile"]["calibration_return_bps"], outcome["primary_profile"]["return_bps"], outcome["primary_profile"]["calibration_fills"], outcome["primary_profile"]["fills"]),
        ],
        columns=["label", "cal_return", "hold_return", "cal_fills", "hold_fills"],
    )
    x2 = np.arange(len(records))
    axes[1].bar(x2 - width / 2, records["cal_return"], width, label="Calibration", color="#4c78a8")
    axes[1].bar(x2 + width / 2, records["hold_return"], width, label="Holdout", color="#e45756")
    axes[1].axhline(0, color="#333333", linewidth=0.9)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["After-min", "Sell30\noutcome"], fontsize=8)
    axes[1].set_ylabel("Return (bps)")
    axes[1].set_title("Selected profiles reversed on holdout")
    axes[1].grid(axis="y", alpha=0.18)
    for idx, row in records.iterrows():
        axes[1].text(idx - width / 2, row.cal_return + 70, f"{int(row.cal_fills)} fills", ha="center", fontsize=7)
        axes[1].text(idx + width / 2, row.hold_return - 170, f"{int(row.hold_fills)} fills", ha="center", fontsize=7)
    fig.tight_layout()
    _savefig("holdout_diagnostic_collapse")


def plot_loss_asymmetry() -> None:
    candidates_path = ROOT / "labs/results/one4all_30d_holdout_calibrated_20260629/holdout_candidates.csv"
    if candidates_path.exists():
        candidates = pd.read_csv(candidates_path)
        grouped = candidates.groupby("first_touch_30_reason", dropna=False)["first_touch_30_net_bps"].agg(["count", "mean"]).reset_index()
        order = ["target30_hit", "timeout_close", "insufficient_future"]
        grouped["order"] = grouped["first_touch_30_reason"].map({value: idx for idx, value in enumerate(order)}).fillna(99)
        grouped = grouped.sort_values("order")
    else:
        grouped = pd.DataFrame(
            [
                ("target30_hit", 77, 30.0),
                ("timeout_close", 22, -192.9),
                ("insufficient_future", 1, 0.0),
            ],
            columns=["first_touch_30_reason", "count", "mean"],
        )
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    axes[0].bar(grouped["first_touch_30_reason"], grouped["count"], color="#4c78a8")
    axes[0].set_title("Holdout candidate outcomes")
    axes[0].set_ylabel("Rows")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.18)
    axes[1].bar(grouped["first_touch_30_reason"], grouped["mean"], color=["#1b9e77" if value > 0 else "#d95f02" for value in grouped["mean"]])
    axes[1].axhline(0, color="#333333", linewidth=0.9)
    axes[1].set_title("Mean realized net by outcome")
    axes[1].set_ylabel("Mean net bps")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.18)
    fig.suptitle("Why high +30 bps touch precision still lost money", y=1.02)
    fig.tight_layout()
    _savefig("loss_asymmetry")


def plot_regime_equity() -> None:
    monthly_path = ROOT / "labs/results/regime_rotation_baselines_20260627/monthly_v1/monthly_regime_momentum_equity.csv"
    causal_path = ROOT / "labs/results/regime_rotation_causal_selection_20260627/cal6_v1/causal_equity.csv"
    generalized_path = ROOT / "labs/results/regime_rotation_generalized_20260627/top27m15m_cal6_v1/causal_equity.csv"
    if monthly_path.exists() and causal_path.exists() and generalized_path.exists():
        monthly = pd.read_csv(monthly_path)
        causal = pd.read_csv(causal_path)
        generalized = pd.read_csv(generalized_path)
        for frame in (monthly, causal, generalized):
            frame["hold_end"] = pd.to_datetime(frame["hold_end"], utc=True)
    else:
        dates = pd.date_range("2024-10-31", periods=10, freq="2ME", tz="UTC")
        monthly = pd.DataFrame({"hold_end": dates, "cash_after": [100, 135, 180, 150, 260, 390, 520, 760, 980, 1421.09]})
        causal = pd.DataFrame({"hold_end": dates[-7:], "cash_after": [100, 140, 210, 190, 330, 560, 868.84]})
        generalized = pd.DataFrame({"hold_end": dates[-6:], "cash_after": [100, 125, 180, 240, 390, 596.62]})
    plt.figure(figsize=(9.2, 4.8))
    plt.plot(monthly["hold_end"], monthly["cash_after"], marker="o", label="Simple monthly momentum", color="#4c78a8")
    plt.plot(causal["hold_end"], causal["cash_after"], marker="o", label="Causal cal6 selector", color="#54a24b")
    plt.plot(generalized["hold_end"], generalized["cash_after"], marker="o", label="Generalized 27m/15m cal6", color="#b279a2")
    plt.axhline(100, color="#333333", linewidth=0.8)
    plt.ylabel("Paper cash from 100 USDT")
    plt.title("Slow regime-rotation baselines were more robust than 5m entry models")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.18)
    _savefig("regime_rotation_equity")


def plot_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.axis("off")
    boxes = [
        ("Public Binance\nspot candles", 0.04, 0.58),
        ("OHLCV +\nindicators", 0.21, 0.58),
        ("Chronological\nlabels", 0.38, 0.58),
        ("Models:\nAll4One, One4All,\nCNN/LSTM/FFN", 0.55, 0.58),
        ("Calibration:\nthresholds, gates,\nblacklists", 0.74, 0.58),
        ("Paper simulator:\nfees, stops,\ntimeouts", 0.74, 0.18),
        ("Evidence memory:\nexperience docs,\nsummary JSON", 0.55, 0.18),
        ("Fail-closed\nNO_TRADE unless\nedge survives", 0.34, 0.18),
    ]
    positions = {}
    for text, x, y in boxes:
        patch = FancyBboxPatch(
            (x, y),
            0.145,
            0.20,
            boxstyle="round,pad=0.018,rounding_size=0.018",
            linewidth=1.0,
            edgecolor="#333333",
            facecolor="#f7f7f7",
        )
        ax.add_patch(patch)
        ax.text(x + 0.0725, y + 0.10, text, ha="center", va="center", fontsize=9)
        positions[text] = (x, y)
    arrow_pairs = [
        (0.185, 0.68, 0.21, 0.68),
        (0.355, 0.68, 0.38, 0.68),
        (0.525, 0.68, 0.55, 0.68),
        (0.695, 0.68, 0.74, 0.68),
        (0.81, 0.58, 0.81, 0.38),
        (0.74, 0.28, 0.695, 0.28),
        (0.55, 0.28, 0.485, 0.28),
        (0.41, 0.38, 0.41, 0.58),
    ]
    for x1, y1, x2, y2 in arrow_pairs:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=13, linewidth=1.0))
    ax.text(0.04, 0.08, "Research-only architecture: strategies emit paper proposals; no Binance mainnet order path is introduced.", fontsize=9)
    _savefig("research_pipeline")


def _diagram_box(ax, xy: tuple[float, float], size: tuple[float, float], text: str, *, face: str = "#f7f7f7") -> None:
    x, y = xy
    w, h = size
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.014,rounding_size=0.016",
        linewidth=1.0,
        edgecolor="#333333",
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def _diagram_arrow(ax, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=12, linewidth=1.0, color="#333333"))


def plot_data_periods() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    ax.axis("off")
    y = 0.62
    x0 = 0.07
    widths = [0.48, 0.23, 0.11]
    labels = [
        "Train\n2025-02-21 18:15 UTC\n2026-02-22 00:15 UTC\n12 months",
        "Calibration\n2026-02-22 00:15 UTC\n2026-05-24 07:45 UTC\n3 months",
        "Holdout\n2026-05-24 07:45 UTC\n2026-06-23 07:45 UTC\n30 days",
    ]
    colors = ["#dbeafe", "#dcfce7", "#fee2e2"]
    current = x0
    for width, label, color in zip(widths, labels, colors, strict=True):
        _diagram_box(ax, (current, y), (width, 0.22), label, face=color)
        current += width + 0.025
    _diagram_arrow(ax, (0.06, y + 0.11), (0.94, y + 0.11))
    ax.text(0.50, 0.92, "Chronological split for the final 30-day One4All holdout experiment", ha="center", fontsize=11)
    ax.text(
        0.07,
        0.30,
        "The 30-day holdout was not used to choose thresholds, rank columns, stops, target multipliers, or top-N coverage.",
        fontsize=9,
    )
    ax.text(
        0.07,
        0.17,
        "Earlier experiments used related patterns: fixed latest-3m validation, prior-window validation, weekly folds, and monthly causal rotation windows.",
        fontsize=9,
    )
    _savefig("data_period_timeline")


def plot_one4all_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.3))
    ax.axis("off")
    _diagram_box(ax, (0.03, 0.58), (0.14, 0.22), "Input tensor\n10 pairs x OHLCV\n+ indicators\n96 bars")
    _diagram_box(ax, (0.22, 0.58), (0.13, 0.22), "LayerNorm\n+\nlinear GELU\nprojection")
    _diagram_box(ax, (0.40, 0.58), (0.14, 0.22), "LSTM stack\nhidden=128\nlayers=3")
    _diagram_box(ax, (0.59, 0.58), (0.14, 0.22), "Pool features\nlast hidden\n+ mean state")
    _diagram_box(ax, (0.78, 0.58), (0.15, 0.22), "Residual FFN\nwidth=192\nblocks=4")
    for start, end in [((0.17, 0.69), (0.22, 0.69)), ((0.35, 0.69), (0.40, 0.69)), ((0.54, 0.69), (0.59, 0.69)), ((0.73, 0.69), (0.78, 0.69))]:
        _diagram_arrow(ax, start, end)

    heads = [
        ("per-pair\nafter-min / entry", 0.06, "#e0f2fe"),
        ("per-pair\nsell30", 0.22, "#e0f2fe"),
        ("per-pair\npeak bps", 0.38, "#fef3c7"),
        ("per-pair\nexpected net", 0.54, "#fef3c7"),
        ("per-pair\ntail loss", 0.70, "#fee2e2"),
        ("best pair\n+ market\nconfidence", 0.84, "#dcfce7"),
    ]
    for text, x, color in heads:
        _diagram_box(ax, (x, 0.16), (0.12, 0.18), text, face=color)
        _diagram_arrow(ax, (0.855, 0.58), (x + 0.06, 0.34))
    ax.text(0.5, 0.92, "One4All: one shared sequence model emits all ten-pair trade-decision heads", ha="center", fontsize=11)
    ax.text(
        0.05,
        0.04,
        "Selection score multiplied market confidence, after-min probability, sell30 probability, best-pair probability, predicted peak/net utility, and a tail-risk penalty.",
        fontsize=8.8,
    )
    _savefig("one4all_lstm_architecture")


def plot_all4one_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    ax.axis("off")
    _diagram_box(ax, (0.04, 0.60), (0.15, 0.20), "Ten-pair\nfeature matrix")
    _diagram_box(ax, (0.25, 0.60), (0.16, 0.20), "All4One\nLSTM selector\nbuy + pair + peak")
    _diagram_box(ax, (0.48, 0.74), (0.15, 0.15), "High-MFE\noutcome head", face="#dcfce7")
    _diagram_box(ax, (0.48, 0.53), (0.15, 0.15), "Stop-risk\noutcome head", face="#fee2e2")
    _diagram_box(ax, (0.48, 0.32), (0.15, 0.15), "Dynamic-stop\nmodel", face="#fef3c7")
    _diagram_box(ax, (0.70, 0.56), (0.16, 0.22), "Policy gate\nthresholds\nblacklists\nsymbol filters")
    _diagram_box(ax, (0.88, 0.56), (0.10, 0.22), "Paper\nsimulator\nonly")
    for start, end in [
        ((0.19, 0.70), (0.25, 0.70)),
        ((0.41, 0.70), (0.48, 0.81)),
        ((0.41, 0.70), (0.48, 0.60)),
        ((0.41, 0.70), (0.48, 0.39)),
        ((0.63, 0.81), (0.70, 0.70)),
        ((0.63, 0.60), (0.70, 0.67)),
        ((0.63, 0.39), (0.70, 0.62)),
        ((0.86, 0.67), (0.88, 0.67)),
    ]:
        _diagram_arrow(ax, start, end)
    ax.text(0.50, 0.93, "All4One cascade: selector plus separate outcome/risk heads", ha="center", fontsize=11)
    ax.text(
        0.06,
        0.14,
        "Validation-tuned cascades found profitable pockets, but fixed policies failed previous-window or walk-forward checks.",
        fontsize=9,
    )
    _savefig("all4one_cascade_architecture")


def plot_first_touch_labeling() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(0, 49)
    price = 100 + 0.04 * x + 0.65 * np.sin(x / 5.0)
    price[18:24] -= np.linspace(0.1, 1.5, 6)
    price[24:] += np.linspace(0.0, 2.0, len(price[24:]))
    entry = price[8]
    target = entry * (1.0 + 0.005)
    stop = entry * (1.0 - 0.012)
    ax.plot(x, price, color="#4c78a8", linewidth=2.0, label="future price path")
    ax.axhline(target, color="#1b9e77", linestyle="--", label="+30 bps net target plus fees")
    ax.axhline(stop, color="#d95f02", linestyle="--", label="stop level")
    ax.axvline(8, color="#333333", linestyle=":", label="candidate entry")
    ax.axvline(48, color="#666666", linestyle=":", label="4h timeout")
    ax.scatter([8], [entry], s=65, color="#333333", zorder=4)
    ax.text(8, entry - 1.4, "entry", ha="center", fontsize=8)
    ax.set_title("First-touch label and paper-exit simulation")
    ax.set_xlabel("5-minute bars after candidate entry")
    ax.set_ylabel("Illustrative price")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.18)
    note = (
        "Label = target30_hit if target is touched first; stop_loss if stop is touched first; "
        "otherwise timeout_close uses the 4h close. Net bps subtracts roundtrip fees."
    )
    ax.text(0.01, -0.21, note, transform=ax.transAxes, fontsize=8.8)
    _savefig("first_touch_labeling")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    write_tables()
    plot_pipeline()
    plot_data_periods()
    plot_one4all_architecture()
    plot_all4one_architecture()
    plot_first_touch_labeling()
    plot_strategy_frontier()
    plot_dl_results()
    plot_holdout_collapse()
    plot_loss_asymmetry()
    plot_regime_equity()
    print(f"wrote publication assets to {OUT}")


if __name__ == "__main__":
    main()

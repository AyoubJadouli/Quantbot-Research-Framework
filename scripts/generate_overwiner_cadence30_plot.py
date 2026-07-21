#!/usr/bin/env python3
"""Generate the compact forced-30-minute cadence result figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

POLICIES = (
    "small_gru_argmax",
    "fit_constant_argmax",
    "return15_momentum",
    "return15_reversal",
    "return60_momentum",
    "return60_reversal",
)
LABELS = (
    "Small GRU",
    "Fit constant",
    "15m momentum",
    "15m reversal",
    "60m momentum",
    "60m reversal",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trades",
        type=Path,
        default=Path(
            "labs/results/overwiner-cadence30/full-20260703-v1/trades.csv"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "labs/results/overwiner-cadence30/full-20260703-v1/plots/"
            "cadence30-performance.png"
        ),
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    trades = pd.read_csv(args.trades)
    if set(trades["policy"]) != set(POLICIES):
        raise ValueError("trade file does not contain the six frozen policies")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    colors = plt.cm.tab10(np.arange(len(POLICIES)))
    gross_means: list[float] = []
    net_means: list[float] = []
    for policy, label, color in zip(POLICIES, LABELS, colors, strict=True):
        rows = trades.loc[trades["policy"] == policy].sort_values(
            ["decision_timestamp_ns", "fold_id"],
            kind="stable",
        )
        net = rows["realized_net_bps_after_21bps"].to_numpy(dtype=np.float64)
        if len(net) != 4_368:
            raise ValueError(f"{policy} does not contain 4,368 trades")
        factors = 1.0 + net / 10_000.0
        if np.any(factors <= 0.0):
            raise ValueError("trade return creates a non-positive equity factor")
        equity = np.exp(np.cumsum(np.log(factors)))
        axes[0].plot(np.arange(1, len(equity) + 1), equity, label=label, color=color)
        net_means.append(float(net.mean()))
        gross_means.append(float(net.mean() + 21.0))

    axes[0].set_yscale("log")
    axes[0].set_title("Normalized full-slot equity (log scale)")
    axes[0].set_xlabel("Sequential 30-minute trades")
    axes[0].set_ylabel("Equity multiple")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    positions = np.arange(len(POLICIES))
    width = 0.38
    axes[1].bar(
        positions - width / 2,
        gross_means,
        width,
        label="Gross before 21 bps",
        color="#4C78A8",
    )
    axes[1].bar(
        positions + width / 2,
        net_means,
        width,
        label="Net after 21 bps",
        color="#E45756",
    )
    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].set_xticks(positions, LABELS, rotation=28, ha="right")
    axes[1].set_ylabel("Mean return per trade (bps)")
    axes[1].set_title("The fee overwhelms every causal selector")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    figure.suptitle("OverWiner forced one-trade-per-30-min screen — 4,368 trades/policy")
    figure.tight_layout()
    figure.savefig(args.out, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

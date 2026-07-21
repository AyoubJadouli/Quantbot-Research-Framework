#!/usr/bin/env python3
"""Generate deterministic plots from an OverWiner architecture-screen summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ARCHITECTURES = ("patch_mixer", "dilated_tcn_graph", "axial_attention")
LABELS = ("Patch Mixer", "TCN + graph", "Axial attention")
COLORS = ("#2f6bff", "#f59e0b", "#8b5cf6")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    return parser


def _mapping(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("plot input must contain JSON objects")
    return {str(key): item for key, item in value.items()}


def _load(path: Path) -> dict[str, Any]:
    return _mapping(json.loads(path.read_text(encoding="utf-8")))


def _finish(fig: Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = _parser().parse_args()
    summary = _load(args.summary)
    decisions = _mapping(summary["futility_decisions"])
    fold_results = _mapping(summary["fold_results"])
    args.out.mkdir(parents=True, exist_ok=True)

    pooled = np.asarray(
        [
            float(cast(float, _mapping(decisions[name])["pooled_total_loss_ratio"]))
            for name in ARCHITECTURES
        ]
    )
    folds = ("july", "september", "november")
    fold_ratios = np.asarray(
        [
            [
                float(cast(float, _mapping(row)["total_loss_ratio"]))
                for row in cast(list[object], _mapping(decisions[name])["folds"])
            ]
            for name in ARCHITECTURES
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(LABELS, pooled, color=COLORS)
    axes[0].axhline(1.0, color="#111827", linewidth=1.2, label="constant parity")
    axes[0].axhline(0.995, color="#dc2626", linestyle="--", label="frozen pass gate")
    axes[0].set_ylim(0.99, max(1.012, float(pooled.max()) + 0.003))
    axes[0].set_ylabel("candidate / constant total loss")
    axes[0].set_title("Pooled pre-December surface loss")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(frameon=False)
    x = np.arange(len(folds))
    width = 0.24
    for index, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        axes[1].bar(
            x + (index - 1) * width,
            fold_ratios[index],
            width,
            label=label,
            color=color,
        )
    axes[1].axhline(1.0, color="#111827", linewidth=1.2)
    axes[1].axhline(1.02, color="#dc2626", linestyle="--", label="single-fold ceiling")
    axes[1].set_ylim(0.99, 1.03)
    axes[1].set_xticks(x, [value.title() for value in folds])
    axes[1].set_ylabel("candidate / constant total loss")
    axes[1].set_title("Frozen fold ratios")
    axes[1].legend(frameon=False, fontsize=8)
    _finish(fig, args.out / "architecture-loss-ratios.png")

    baseline_regret = np.asarray(
        [
            float(
                cast(
                    float,
                    _mapping(
                        cast(list[object], fold_results[ARCHITECTURES[0]])[fold_index]
                    )["baseline_mean_cash_aware_regret_bps"],
                )
            )
            for fold_index in range(len(folds))
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar([value.title() for value in folds], baseline_regret, color="#64748b")
    axes[0].set_ylabel("cash-aware regret (bps)")
    axes[0].set_title("Oracle opportunity left by cash abstention")
    axes[0].text(
        0.5,
        0.92,
        "All candidates = baseline; regret delta 0.0 bps",
        transform=axes[0].transAxes,
        ha="center",
        va="top",
    )
    cash_rates = np.asarray(
        [
            np.mean(
                [
                    float(cast(float, _mapping(row)["candidate_cash_rate"]))
                    for row in cast(list[object], fold_results[name])
                ]
            )
            for name in ARCHITECTURES
        ]
    )
    axes[1].bar(LABELS, cash_rates * 100.0, color=COLORS)
    axes[1].set_ylim(0.0, 105.0)
    axes[1].set_ylabel("validation decisions choosing cash (%)")
    axes[1].set_title("+10-bps stressed candidate behavior")
    axes[1].tick_params(axis="x", rotation=15)
    _finish(fig, args.out / "architecture-cash-regret.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

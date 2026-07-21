#!/usr/bin/env python3
"""Audit day-block uncertainty for the sealed support-adjusted v2 diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_SOURCE = Path(
    "labs/results/overwiner-after-min-buy-sell/"
    "support-adjusted-posthoc-20260705-v2"
)
DEFAULT_OUTPUT = Path(
    "labs/results/overwiner-after-min-buy-sell/"
    "support-adjusted-posthoc-20260705-v2-analysis"
)
WINDOWS = ("november_validation", "december_final", "consumed_2026h1")
COSTS = (21, 31, 41)
BOOTSTRAP_DRAWS = 20_000
SEED = 20_260_761


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit paired UTC-day uncertainty for the sealed v2 replay."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    return parser


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_source(source: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    summary = _mapping(
        json.loads((source / "summary.json").read_text(encoding="utf-8")),
        "summary",
    )
    if (
        summary.get("status")
        != "SUPPORT_ADJUSTED_UNDERPOWERED_POSTHOC_NEVER_PROMOTABLE"
        or summary.get("operational_action") != "NO_TRADE"
        or summary.get("never_promotable") is not True
    ):
        raise ValueError("uncertainty audit requires the sealed non-promotable v2 result")
    manifest = _mapping(
        json.loads((source / "artifact-manifest.json").read_text(encoding="utf-8")),
        "artifact manifest",
    )
    mismatches = [
        name
        for name, expected in manifest.items()
        if _sha256(source / name) != str(expected)
    ]
    if mismatches:
        raise ValueError(f"sealed v2 artifact hashes changed: {mismatches}")
    selection = _mapping(
        json.loads((source / "selection-manifest.json").read_text(encoding="utf-8")),
        "selection",
    )
    seal = _mapping(
        json.loads((source / "selection-seal.json").read_text(encoding="utf-8")),
        "selection seal",
    )
    if seal.get("selection_manifest_sha256") != _sha256(
        source / "selection-manifest.json"
    ):
        raise ValueError("selection seal no longer matches the v2 manifest")
    return summary, selection


def _daily_values(metrics: Mapping[str, object]) -> dict[str, float]:
    raw = _mapping(metrics.get("daily_log_returns"), "daily log returns")
    return {str(day): float(value) for day, value in raw.items()}


def _paired_day_bootstrap(
    learned: Mapping[str, object],
    constant: Mapping[str, object],
    *,
    draws: int,
    seed: int,
) -> dict[str, float | int]:
    learned_daily = _daily_values(learned)
    constant_daily = _daily_values(constant)
    days = sorted(set(learned_daily) | set(constant_daily))
    if not days or draws < 1:
        raise ValueError("bootstrap requires at least one UTC day and one draw")
    learned_values = np.asarray([learned_daily.get(day, 0.0) for day in days])
    constant_values = np.asarray([constant_daily.get(day, 0.0) for day in days])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(days), size=(draws, len(days)))
    learned_draw = learned_values[indices].sum(axis=1)
    constant_draw = constant_values[indices].sum(axis=1)
    difference_draw = learned_draw - constant_draw

    def interval(values: np.ndarray) -> tuple[float, float]:
        bounds = np.quantile(values, (0.025, 0.975))
        return float(bounds[0]), float(bounds[1])

    learned_low, learned_high = interval(learned_draw)
    constant_low, constant_high = interval(constant_draw)
    difference_low, difference_high = interval(difference_draw)
    return {
        "utc_days": len(days),
        "draws": draws,
        "learned_total_log_return": float(learned_values.sum()),
        "learned_ci95_low": learned_low,
        "learned_ci95_high": learned_high,
        "constant_total_log_return": float(constant_values.sum()),
        "constant_ci95_low": constant_low,
        "constant_ci95_high": constant_high,
        "learned_minus_constant": float(
            learned_values.sum() - constant_values.sum()
        ),
        "difference_ci95_low": difference_low,
        "difference_ci95_high": difference_high,
        "bootstrap_probability_learned_beats_constant": float(
            np.mean(difference_draw > 0.0)
        ),
    }


def _support_table(source: Path) -> list[dict[str, object]]:
    frame = pd.read_csv(source / "frozen-oof-buy-episodes.csv")
    rows: list[dict[str, object]] = []
    for fold, group in frame.groupby("fold", sort=False):
        shares = group["symbol"].value_counts(normalize=True)
        rows.append(
            {
                "fold": str(fold),
                "episodes": int(len(group)),
                "active_days": int(
                    pd.to_datetime(group["decision_time"], utc=True)
                    .dt.floor("D")
                    .nunique()
                ),
                "symbols": int(group["symbol"].nunique()),
                "buy_label_precision": float(group["buy_label"].mean()),
                "largest_symbol_share": float(shares.iloc[0]),
                "top_two_symbol_share": float(shares.iloc[:2].sum()),
            }
        )
    return rows


def main() -> int:
    args = _parser().parse_args()
    if args.draws < 1:
        raise SystemExit("--draws must be positive")
    summary, selection = _verify_source(args.source)
    diagnostics = _mapping(summary.get("scenario_diagnostics"), "scenario diagnostics")
    rows: list[dict[str, object]] = []
    for window_index, window in enumerate(WINDOWS):
        for cost_index, cost in enumerate(COSTS):
            learned_key = f"{window}_learned@{cost}bps"
            constant_key = f"{window}_constant@{cost}bps"
            bootstrap_result = _paired_day_bootstrap(
                _mapping(diagnostics.get(learned_key), learned_key),
                _mapping(diagnostics.get(constant_key), constant_key),
                draws=args.draws,
                seed=SEED + window_index * 10 + cost_index,
            )
            rows.append(
                {"window": window, "cost_bps": cost, **bootstrap_result}
            )
    bootstrap = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    bootstrap.to_csv(args.out / "paired-day-bootstrap.csv", index=False)
    support = _support_table(args.source)
    candidate_frame = pd.read_csv(args.source / "sell-model-selection.csv")
    selected = candidate_frame.loc[candidate_frame["selected"].astype(bool)].iloc[0]
    result: dict[str, object] = {
        "schema_version": "overwiner-after-min-v2-uncertainty.v1",
        "status": "UNDERPOWERED_MODEL_SELECTION_INCONCLUSIVE_AND_ECONOMICALLY_NEGATIVE",
        "operational_action": "NO_TRADE",
        "never_promotable": True,
        "source_status": summary["status"],
        "source_sha256": {
            "summary.json": _sha256(args.source / "summary.json"),
            "scenario-summary.csv": _sha256(args.source / "scenario-summary.csv"),
            "sell-model-selection.csv": _sha256(
                args.source / "sell-model-selection.csv"
            ),
            "selection-manifest.json": _sha256(
                args.source / "selection-manifest.json"
            ),
        },
        "bootstrap": {
            "unit": "paired_utc_day",
            "draws": args.draws,
            "seed": SEED,
            "csv": "paired-day-bootstrap.csv",
        },
        "support": support,
        "model_capacity": {
            "sell_input_features": 167,
            "july_fit_episodes": int(selection["oof_episode_counts"]["jul_2025"]),
            "ridge_parameters": 5_040,
            "mlp_64_32_parameters": 14_014,
            "mlp_96_48_parameters": 22_542,
            "selected_candidate": str(selected["candidate"]),
        },
        "selection_uncertainty": (
            "INCONCLUSIVE: per-episode predictions for all three candidate models were not "
            "retained, so selection-frequency block bootstrap cannot be reconstructed from "
            "the sealed artifacts. Point selection is not treated as stable evidence."
        ),
        "economic_conclusion": (
            "Point gross expectancy is near zero or negative and far below the 21-bps cost in "
            "November, December, and the consumed January-June diagnostic. Day-block intervals "
            "are descriptive post-hoc uncertainty only."
        ),
    }
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

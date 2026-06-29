from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from quantbot.backtest.engine import run_backtest
from quantbot.config.loader import load_config
from quantbot.config.schema import AppConfig
from quantbot.ml.baseline import load_model


@dataclass(frozen=True)
class SweepCandidate:
    name: str
    momentum_threshold_bps: Decimal
    exit_momentum_bps: Decimal
    min_expected_net_edge_bps: Decimal
    max_relative_spread_bps: Decimal
    max_volatility_bps: Decimal
    min_volatility_bps: Decimal
    abstention_probability: float
    order_notional: Decimal


DEFAULT_GRID: list[SweepCandidate] = [
    SweepCandidate("baseline", Decimal("6"), Decimal("-4"), Decimal("0"), Decimal("35"), Decimal("350"), Decimal("0"), 0.55, Decimal("25")),
    SweepCandidate("loose_momentum", Decimal("3"), Decimal("-25"), Decimal("-5"), Decimal("45"), Decimal("450"), Decimal("0"), 0.40, Decimal("25")),
    SweepCandidate("very_loose_momentum", Decimal("1"), Decimal("-50"), Decimal("-10"), Decimal("60"), Decimal("600"), Decimal("0"), 0.25, Decimal("25")),
    SweepCandidate("rules_active", Decimal("1"), Decimal("-50"), Decimal("-10"), Decimal("60"), Decimal("600"), Decimal("0"), 0.55, Decimal("25")),
    SweepCandidate("small_orders", Decimal("1"), Decimal("-50"), Decimal("-10"), Decimal("60"), Decimal("600"), Decimal("0"), 0.20, Decimal("10")),
    SweepCandidate("fast_breakout", Decimal("8"), Decimal("-25"), Decimal("-2"), Decimal("45"), Decimal("500"), Decimal("0"), 0.30, Decimal("25")),
    SweepCandidate("hold_winner_exploratory", Decimal("1"), Decimal("-100"), Decimal("-40"), Decimal("80"), Decimal("800"), Decimal("0"), 0.02, Decimal("50")),
]


def _candidate_config(config: AppConfig, candidate: SweepCandidate) -> AppConfig:
    strategy = config.strategy.model_copy(
        update={
            "momentum_threshold_bps": candidate.momentum_threshold_bps,
            "exit_momentum_bps": candidate.exit_momentum_bps,
            "max_relative_spread_bps": candidate.max_relative_spread_bps,
            "max_volatility_bps": candidate.max_volatility_bps,
            "min_volatility_bps": candidate.min_volatility_bps,
            "order_notional": candidate.order_notional,
        }
    )
    risk = config.risk.model_copy(
        update={
            "min_expected_net_edge_bps": candidate.min_expected_net_edge_bps,
            "max_order_notional": max(config.risk.max_order_notional, candidate.order_notional),
        }
    )
    ml = config.ml.model_copy(update={"abstention_probability": candidate.abstention_probability})
    return config.model_copy(update={"strategy": strategy, "risk": risk, "ml": ml})


def run_parameter_sweep(
    config_path: str | Path,
    events_path: str | Path,
    out_dir: str | Path,
    model_path: str | Path | None = None,
    include_rules: bool = True,
) -> dict[str, Any]:
    base_config = load_config(config_path)
    model = load_model(model_path) if model_path else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for candidate in DEFAULT_GRID:
        config = _candidate_config(base_config, candidate)
        modes = ["rules"] if model is None else ["ml"]
        if include_rules and model is not None:
            modes.append("rules")
        for mode in modes:
            run_name = f"{candidate.name}_{mode}"
            result = run_backtest(
                config,
                events_path,
                out / run_name,
                model=model if mode == "ml" else None,
                mode="ml" if mode == "ml" else "rules",
            )
            summary = result.summary
            records.append(
                {
                    "run": run_name,
                    "candidate": candidate.name,
                    "mode": mode,
                    "momentum_threshold_bps": str(candidate.momentum_threshold_bps),
                    "exit_momentum_bps": str(candidate.exit_momentum_bps),
                    "min_expected_net_edge_bps": str(candidate.min_expected_net_edge_bps),
                    "max_relative_spread_bps": str(candidate.max_relative_spread_bps),
                    "max_volatility_bps": str(candidate.max_volatility_bps),
                    "abstention_probability": candidate.abstention_probability,
                    "order_notional": str(candidate.order_notional),
                    **summary,
                    "out": str(out / run_name),
                }
            )
    frame = pd.DataFrame(records)
    frame = frame.sort_values(
        ["total_return_bps", "orders", "max_drawdown_bps"],
        ascending=[False, False, True],
    )
    csv_path = out / "sweep_results.csv"
    json_path = out / "sweep_results.json"
    frame.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(frame.to_dict(orient="records"), indent=2, sort_keys=True), encoding="utf-8")
    best = frame.iloc[0].to_dict() if not frame.empty else {}
    summary = {
        "best": best,
        "rows": int(len(frame)),
        "csv": str(csv_path),
        "json": str(json_path),
        "note": "Parameter sweep is exploratory and overfit-prone; do not treat as live evidence.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return summary

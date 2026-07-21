#!/usr/bin/env python3
"""Post-hoc fine-tuning diagnostic for monthly regime rotation.

This runner is research-only.  It loads the same official public daily panel as
the frozen robust-regime-rotation campaign, sweeps bounded selector parameters,
and replays long/cash target weights through the audited portfolio engine.  It
does not expose credentials, broker adapters, or any order path.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantbot.research import published_strategy_comparison as portfolio_core
from quantbot.research import robust_regime_rotation as rotation_core
from scripts import run_robust_regime_rotation as frozen_runner


DEFAULT_OUT = Path("labs/results/regime-rotation-fine-tune/posthoc-20260706-v1")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Research-only post-hoc fine-tune sweep for monthly regime rotation. "
            "Operational action remains NO_TRADE."
        )
    )
    parser.add_argument("--config", type=Path, default=frozen_runner.DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional positive cap on the number of specs, useful for smoke checks.",
    )
    return parser


def _spec_candidates() -> list[tuple[str, rotation_core.GuardedRotationSpec]]:
    base = rotation_core.GuardedRotationSpec()
    formation_profiles = {
        "canonical": (30, 45, 60, 90, 120),
        "short_mid": (20, 30, 45, 60, 90),
        "mid_wide": (45, 60, 90, 120, 180),
    }
    topk_profiles = {
        "top1": (1,),
        "top12": (1, 2),
        "top123": (1, 2, 3),
    }
    market_profiles = {
        "canonical_mkt": (-500.0, 0.0, 500.0, 1000.0),
        "positive_mkt": (0.0, 500.0, 1000.0, 1500.0),
        "loose_mkt": (-1000.0, -500.0, 0.0, 500.0),
    }
    selected_profiles = {
        "canonical_sel": (0.0, 500.0, 1000.0, 2000.0),
        "strict_sel": (500.0, 1000.0, 1500.0, 2500.0),
        "wide_sel": (0.0, 1000.0, 2000.0, 3000.0),
    }
    risk_profiles = {
        "canonical_risk": {
            "max_drawdown_weight": 0.2,
            "loss_penalty_bps": 150.0,
            "low_trade_penalty_bps": 250.0,
            "concentration_limit": 0.45,
            "concentration_penalty_bps": 1500.0,
        },
        "return_first": {
            "max_drawdown_weight": 0.1,
            "loss_penalty_bps": 75.0,
            "low_trade_penalty_bps": 100.0,
            "concentration_limit": 0.60,
            "concentration_penalty_bps": 750.0,
        },
        "balanced": {
            "max_drawdown_weight": 0.3,
            "loss_penalty_bps": 150.0,
            "low_trade_penalty_bps": 250.0,
            "concentration_limit": 0.45,
            "concentration_penalty_bps": 2000.0,
        },
        "risk_first": {
            "max_drawdown_weight": 0.5,
            "loss_penalty_bps": 250.0,
            "low_trade_penalty_bps": 400.0,
            "concentration_limit": 0.35,
            "concentration_penalty_bps": 3000.0,
        },
    }
    calibration_windows = (6, 9, 12, 18)

    candidates: list[tuple[str, rotation_core.GuardedRotationSpec]] = []
    for cal in calibration_windows:
        for formation_name, formation_days in formation_profiles.items():
            for topk_name, top_k in topk_profiles.items():
                for market_name, market_thresholds in market_profiles.items():
                    for selected_name, selected_thresholds in selected_profiles.items():
                        for risk_name, risk_kwargs in risk_profiles.items():
                            name = (
                                f"cal{cal}_{formation_name}_{topk_name}_"
                                f"{market_name}_{selected_name}_{risk_name}"
                            )
                            spec = replace(
                                base,
                                calibration_windows=cal,
                                formation_days_values=formation_days,
                                top_k_values=top_k,
                                market_threshold_bps_values=market_thresholds,
                                min_selected_formation_bps_values=selected_thresholds,
                                **risk_kwargs,
                            )
                            candidates.append((name, spec))
    return candidates


def _strategy_row(
    *,
    spec_id: str,
    spec: rotation_core.GuardedRotationSpec,
    strategy_id: str,
    cost: float,
    result: portfolio_core.PortfolioResult,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    summary = dict(result.summary)
    return {
        "spec_id": spec_id,
        "strategy_id": strategy_id,
        "round_trip_cost_bps": cost,
        "ending_equity": float(summary["ending_equity"]),
        "net_compounded_return_bps": float(summary["net_compounded_return_bps"]),
        "maximum_drawdown_bps": float(summary["maximum_drawdown_bps"]),
        "annualized_sharpe": float(summary["annualized_sharpe"]),
        "transaction_events": int(summary["transaction_events"]),
        "positive_months": int(summary["positive_months"]),
        "traded_months": int(diagnostics["traded_months"]),
        "target_active_months": int(diagnostics["target_active_months"]),
        "winning_months": int(diagnostics["winning_months"]),
        "losing_months": int(diagnostics["losing_months"]),
        "worst_month_bps": float(diagnostics["worst_month_bps"]),
        "monthly_cvar_20_bps": float(diagnostics["monthly_cvar_20_bps"]),
        "calmar_ratio": float(diagnostics["calmar_ratio"]),
        "maximum_pair_target_weight": float(diagnostics["maximum_pair_target_weight"]),
        "maximum_pair_daily_drifted_weight": float(
            diagnostics["maximum_pair_daily_drifted_weight"]
        ),
        "target_invested_concentration": float(diagnostics["target_invested_concentration"]),
        "invested_exposure_concentration": float(diagnostics["invested_exposure_concentration"]),
        "first_half_compounded_return_bps": float(
            diagnostics["first_half_compounded_return_bps"]
        ),
        "second_half_compounded_return_bps": float(
            diagnostics["second_half_compounded_return_bps"]
        ),
        "minimum_leave_one_traded_month_out_equity": float(
            diagnostics["minimum_leave_one_traded_month_out_equity"]
        ),
        "largest_winning_month_log_gain_share": float(
            diagnostics["largest_winning_month_log_gain_share"]
        ),
        "calibration_windows": spec.calibration_windows,
        "formation_days_values": ",".join(str(value) for value in spec.formation_days_values),
        "top_k_values": ",".join(str(value) for value in spec.top_k_values),
        "market_threshold_bps_values": ",".join(
            f"{value:g}" for value in spec.market_threshold_bps_values
        ),
        "min_selected_formation_bps_values": ",".join(
            f"{value:g}" for value in spec.min_selected_formation_bps_values
        ),
        "max_drawdown_weight": spec.max_drawdown_weight,
        "loss_penalty_bps": spec.loss_penalty_bps,
        "low_trade_penalty_bps": spec.low_trade_penalty_bps,
        "concentration_limit": spec.concentration_limit,
        "concentration_penalty_bps": spec.concentration_penalty_bps,
        "operational_action": "NO_TRADE",
    }


def _run_spec(
    panel: portfolio_core.DailyPanel,
    *,
    validation_start: pd.Timestamp,
    validation_end: pd.Timestamp,
    spec_id: str,
    spec: rotation_core.GuardedRotationSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    built, comparison = rotation_core.evaluate_rotation_strategies(
        panel,
        validation_start=validation_start,
        validation_end=validation_end,
        spec=spec,
    )
    summary, monthly = rotation_core.build_campaign_summary(
        comparison,
        starting_equity=100.0,
        spec=spec,
    )
    rows: list[dict[str, Any]] = []
    for item in summary["scenario_summary"]:
        key = f"{item['strategy_id']}@{item['round_trip_cost_bps']:g}bps"
        rows.append(
            _strategy_row(
                spec_id=spec_id,
                spec=spec,
                strategy_id=str(item["strategy_id"]),
                cost=float(item["round_trip_cost_bps"]),
                result=comparison.scenarios[float(item["round_trip_cost_bps"])][
                    str(item["strategy_id"])
                ],
                diagnostics=summary["profile_diagnostics"][key],
            )
        )
    payload = {
        "spec_id": spec_id,
        "spec": spec,
        "spec_dict": asdict(spec),
        "campaign_summary": summary,
        "policy_grid_size": built.policy_grid_size,
        "monthly_returns": monthly,
        "built": built,
        "comparison": comparison,
    }
    return rows, payload


def _skip_row(spec_id: str, spec: rotation_core.GuardedRotationSpec, reason: str) -> dict[str, Any]:
    return {
        "spec_id": spec_id,
        "skip_reason": reason,
        "calibration_windows": spec.calibration_windows,
        "formation_days_values": ",".join(str(value) for value in spec.formation_days_values),
        "top_k_values": ",".join(str(value) for value in spec.top_k_values),
        "market_threshold_bps_values": ",".join(
            f"{value:g}" for value in spec.market_threshold_bps_values
        ),
        "min_selected_formation_bps_values": ",".join(
            f"{value:g}" for value in spec.min_selected_formation_bps_values
        ),
        "max_drawdown_weight": spec.max_drawdown_weight,
        "loss_penalty_bps": spec.loss_penalty_bps,
        "low_trade_penalty_bps": spec.low_trade_penalty_bps,
        "concentration_limit": spec.concentration_limit,
        "concentration_penalty_bps": spec.concentration_penalty_bps,
    }


def _top_rank(frame: pd.DataFrame) -> pd.DataFrame:
    primary = frame[
        (frame["round_trip_cost_bps"] == 31.0) & (frame["strategy_id"] == "guard12_baseline")
    ].copy()
    primary = primary.sort_values(
        [
            "ending_equity",
            "calmar_ratio",
            "minimum_leave_one_traded_month_out_equity",
            "maximum_drawdown_bps",
        ],
        ascending=[False, False, False, False],
    )
    primary.insert(0, "rank", range(1, len(primary) + 1))
    return primary


def main() -> None:
    args = _parser().parse_args()
    config = frozen_runner._load_config(args.config)
    data = frozen_runner._mapping(config["data"], "data")
    validation_start = frozen_runner._utc(data["validation_start"], "validation_start")
    validation_end = frozen_runner._utc(data["validation_end_exclusive"], "validation_end_exclusive")
    archive_end = frozen_runner._utc(data["archive_end_exclusive"], "archive_end_exclusive")
    frames, provenance, archive_hashes = frozen_runner._load_archives(
        config,
        archive_end=archive_end,
        workers_override=args.workers,
    )
    actual_archive_hashes = frozen_runner._rehash_archives(archive_hashes)
    if actual_archive_hashes != archive_hashes:
        raise RuntimeError("archive hashes changed during fine-tune run")
    panel = portfolio_core.load_daily_panel(frames, portfolio_core.SYMBOLS)

    specs = _spec_candidates()
    if args.limit > 0:
        specs = specs[: args.limit]

    all_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    top_payload: dict[str, Any] | None = None
    for index, (spec_id, spec) in enumerate(specs, start=1):
        try:
            rows, payload = _run_spec(
                panel,
                validation_start=validation_start,
                validation_end=validation_end,
                spec_id=spec_id,
                spec=spec,
            )
        except ValueError as exc:
            if "insufficient closed monthly calibration history" not in str(exc):
                raise
            skipped_rows.append(_skip_row(spec_id, spec, str(exc)))
            print(f"[{index}/{len(specs)}] {spec_id} skipped={exc}", flush=True)
            continue
        all_rows.extend(rows)
        current = pd.DataFrame(all_rows)
        leader = _top_rank(current).iloc[0]
        if str(leader["spec_id"]) == spec_id:
            top_payload = payload
        print(
            f"[{index}/{len(specs)}] {spec_id} "
            f"baseline31={rows[5]['ending_equity']:.4f} "
            f"leader={leader['spec_id']}:{leader['ending_equity']:.4f}",
            flush=True,
        )

    if not all_rows:
        raise RuntimeError("no fine-tune rows were produced")

    args.out.mkdir(parents=True, exist_ok=True)
    leaderboard = pd.DataFrame(all_rows)
    ranked = _top_rank(leaderboard)
    leaderboard_path = args.out / "leaderboard.csv"
    ranked_path = args.out / "ranked-baseline31.csv"
    skipped_path = args.out / "skipped-specs.csv"
    leaderboard.to_csv(leaderboard_path, index=False)
    ranked.to_csv(ranked_path, index=False)
    pd.DataFrame(skipped_rows).to_csv(skipped_path, index=False)

    best_spec_id = str(ranked.iloc[0]["spec_id"])
    if top_payload is None or str(top_payload["spec_id"]) != best_spec_id:
        for spec_id, spec in specs:
            if spec_id == best_spec_id:
                _, top_payload = _run_spec(
                    panel,
                    validation_start=validation_start,
                    validation_end=validation_end,
                    spec_id=spec_id,
                    spec=spec,
                )
                break
    assert top_payload is not None

    best_dir = args.out / "best-spec-artifacts"
    artifacts = rotation_core.write_rotation_artifacts(
        best_dir,
        built=top_payload["built"],
        comparison=top_payload["comparison"],
        spec=top_payload["spec"],
        starting_equity=100.0,
        provenance={
            **provenance,
            "fine_tune_spec_id": best_spec_id,
            "posthoc_consumed_data": True,
            "operational_action": "NO_TRADE",
        },
        frozen_config=config,
    )
    monthly_path = args.out / "best-spec-monthly-returns.csv"
    top_payload["monthly_returns"].to_csv(monthly_path, index=False)

    canonical = leaderboard[
        (leaderboard["spec_id"] == "cal12_canonical_top123_canonical_mkt_canonical_sel_canonical_risk")
        & (leaderboard["strategy_id"] == "guard12_baseline")
        & (leaderboard["round_trip_cost_bps"] == 31.0)
    ]
    best = ranked.iloc[0].to_dict()
    canonical_row = canonical.iloc[0].to_dict() if not canonical.empty else {}
    payload = {
        "status": "research_only_posthoc_fine_tune_completed",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "promotion_eligible": False,
        "consumed_evidence": True,
        "specs_evaluated": len(specs),
        "specs_skipped": len(skipped_rows),
        "strategy_rows": len(leaderboard),
        "ranking_rule": "31-bps guard12_baseline ending equity, then Calmar, leave-one-out equity, drawdown",
        "best_baseline31": best,
        "canonical_baseline31": canonical_row,
        "best_minus_canonical_ending_equity": (
            float(best["ending_equity"]) - float(canonical_row.get("ending_equity", 0.0))
            if canonical_row
            else None
        ),
        "artifacts": {
            "leaderboard": str(leaderboard_path),
            "ranked_baseline31": str(ranked_path),
            "skipped_specs": str(skipped_path),
            "best_spec_monthly_returns": str(monthly_path),
            "best_spec_artifacts": str(best_dir),
            "best_spec_artifact_hashes": artifacts["paths"]["artifact_hashes"],
        },
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

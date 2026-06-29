from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from quantbot.research.volume_perturbation import load_compact_candles
from test_regime_rotation_baselines import _summarize
from test_regime_rotation_generalized import (
    _build_candidates,
    _build_window_symbol_stats,
    _compound_return_bps,
    _max_drawdown_bps,
    _parse_float_values,
    _parse_int_values,
)


PARAMETER_COLS = ["formation_days", "top_k", "market_threshold_bps", "min_selected_formation_bps"]


def _parse_penalties(raw: str) -> dict[str, float]:
    penalties: dict[str, float] = {}
    for chunk in raw.split(","):
        if not chunk.strip():
            continue
        key, value = chunk.split(":", maxsplit=1)
        penalties[key.strip()] = float(value.strip())
    return penalties


def _family_mask(candidates: pd.DataFrame, family: str) -> pd.Series:
    if family == "simple":
        return (
            (candidates["top_k"] == 1)
            & (candidates["market_threshold_bps"] == 0.0)
            & (candidates["min_selected_formation_bps"] == 0.0)
        )
    if family == "generalized":
        return pd.Series(True, index=candidates.index)
    if family == "topk_risk":
        return (candidates["top_k"] >= 2) & (candidates["market_threshold_bps"] >= 0.0)
    raise ValueError(f"unknown family: {family}")


def _symbol_concentration_penalty(
    history: pd.DataFrame,
    *,
    concentration_limit: float,
    concentration_penalty_bps: float,
) -> tuple[float, float]:
    traded = history[history["rule_trade"].astype(bool)].copy()
    if traded.empty:
        return 0.0, 0.0

    exposure: dict[str, float] = {}
    total = 0.0
    for selected_symbol in traded["selected_symbol"].astype(str):
        symbols = [symbol for symbol in selected_symbol.split(",") if symbol and symbol != "NO_TRADE"]
        if not symbols:
            continue
        weight = 1.0 / len(symbols)
        for symbol in symbols:
            exposure[symbol] = exposure.get(symbol, 0.0) + weight
            total += weight
    if total <= 0.0:
        return 0.0, 0.0

    max_share = max(exposure.values()) / total
    excess_share = max(0.0, max_share - concentration_limit)
    return max_share, excess_share * concentration_penalty_bps


def _selection_score(
    history: pd.DataFrame,
    *,
    min_trades: int,
    max_drawdown_weight: float,
    loss_penalty_bps: float,
    low_trade_penalty_bps: float,
    no_trade_penalty_bps: float,
    concentration_limit: float,
    concentration_penalty_bps: float,
) -> dict[str, float]:
    trade_count = int(history["rule_trade"].sum())
    return_bps = _compound_return_bps(history["rule_return_bps"])
    max_drawdown_bps = _max_drawdown_bps(history["rule_return_bps"])
    loss_count = int((history["rule_return_bps"] < 0).sum())
    no_trade_count = int((~history["rule_trade"].astype(bool)).sum())
    max_symbol_share, concentration_penalty = _symbol_concentration_penalty(
        history,
        concentration_limit=concentration_limit,
        concentration_penalty_bps=concentration_penalty_bps,
    )
    score = (
        return_bps
        - abs(max_drawdown_bps) * max_drawdown_weight
        - loss_count * loss_penalty_bps
        - max(0, min_trades - trade_count) * low_trade_penalty_bps
        - no_trade_count * no_trade_penalty_bps
        - concentration_penalty
    )
    return {
        "selection_score": float(score),
        "calibration_compounded_return_bps": float(return_bps),
        "calibration_trades": float(trade_count),
        "calibration_losses": float(loss_count),
        "calibration_max_drawdown_bps": float(max_drawdown_bps),
        "calibration_max_symbol_share": float(max_symbol_share),
        "concentration_penalty_bps": float(concentration_penalty),
    }


def _causal_meta_select(
    candidates: pd.DataFrame,
    *,
    families: list[str],
    complex_families: set[str],
    min_complex_family_calibration_windows: int,
    complex_family_min_edge_bps: float,
    calibration_windows: int,
    min_calibration_trades: int,
    max_drawdown_weight: float,
    loss_penalty_bps: float,
    low_trade_penalty_bps: float,
    no_trade_penalty_bps: float,
    concentration_limit: float,
    concentration_penalty_bps: float,
    family_complexity_penalties: dict[str, float],
) -> pd.DataFrame:
    starts = sorted(candidates["hold_start"].unique().tolist())
    rows: list[dict[str, Any]] = []

    for idx, hold_start in enumerate(starts):
        if idx < calibration_windows:
            continue
        history_starts = starts[idx - calibration_windows : idx]
        history = candidates[candidates["hold_start"].isin(history_starts)].copy()
        validation = candidates[candidates["hold_start"] == hold_start].copy()
        selection_rows: list[dict[str, Any]] = []

        for family in families:
            if family in complex_families and calibration_windows < min_complex_family_calibration_windows:
                continue
            if family == "no_trade":
                selection_rows.append(
                    {
                        "family": "no_trade",
                        "formation_days": 0.0,
                        "top_k": 0,
                        "market_threshold_bps": 0.0,
                        "min_selected_formation_bps": 0.0,
                        "selection_score": 0.0,
                        "calibration_compounded_return_bps": 0.0,
                        "calibration_trades": 0.0,
                        "calibration_losses": 0.0,
                        "calibration_max_drawdown_bps": 0.0,
                        "calibration_max_symbol_share": 0.0,
                        "concentration_penalty_bps": 0.0,
                        "family_complexity_penalty_bps": 0.0,
                    }
                )
                continue

            family_history = history[_family_mask(history, family)].copy()
            if family_history.empty:
                continue

            for parameter_values, group in family_history.groupby(PARAMETER_COLS):
                parameter_payload = dict(zip(PARAMETER_COLS, parameter_values, strict=True))
                metrics = _selection_score(
                    group,
                    min_trades=min_calibration_trades,
                    max_drawdown_weight=max_drawdown_weight,
                    loss_penalty_bps=loss_penalty_bps,
                    low_trade_penalty_bps=low_trade_penalty_bps,
                    no_trade_penalty_bps=no_trade_penalty_bps,
                    concentration_limit=concentration_limit,
                    concentration_penalty_bps=concentration_penalty_bps,
                )
                family_penalty = family_complexity_penalties.get(family, 0.0)
                selection_rows.append(
                    {
                        "family": family,
                        **parameter_payload,
                        **metrics,
                        "selection_score": metrics["selection_score"] - family_penalty,
                        "family_complexity_penalty_bps": float(family_penalty),
                    }
                )

        if complex_family_min_edge_bps > 0.0 and "simple" in families:
            simple_scores = [
                row["selection_score"] for row in selection_rows if row["family"] == "simple"
            ]
            if simple_scores:
                simple_best_score = max(float(score) for score in simple_scores)
                selection_rows = [
                    row
                    for row in selection_rows
                    if row["family"] not in complex_families
                    or float(row["selection_score"]) >= simple_best_score + complex_family_min_edge_bps
                ]

        selection = pd.DataFrame(selection_rows).sort_values(
            ["selection_score", "calibration_compounded_return_bps", "calibration_trades"],
            ascending=[False, False, False],
        )
        chosen = selection.iloc[0].to_dict()
        if chosen["family"] == "no_trade":
            selected = validation.iloc[0].to_dict()
            selected.update(
                {
                    "formation_days": 0.0,
                    "top_k": 0,
                    "market_threshold_bps": 0.0,
                    "min_selected_formation_bps": 0.0,
                    "selected_symbol": "NO_TRADE",
                    "selected_formation_bps": 0.0,
                    "selected_hold_bps": 0.0,
                    "rule_trade": False,
                    "rule_return_bps": 0.0,
                }
            )
        else:
            mask = pd.Series(True, index=validation.index)
            for col in PARAMETER_COLS:
                mask &= validation[col] == chosen[col]
            selected = validation[mask].iloc[0].to_dict()
        rows.append({**selected, **{f"chosen_{key}": value for key, value in chosen.items()}})

    return pd.DataFrame(rows)


def _string_counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal meta-selector for monthly regime-rotation policies.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_5y_top_halal_volume_5m"))
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/regime_rotation_meta_selector"))
    parser.add_argument("--start", default="2021-10-01T00:00:00Z")
    parser.add_argument("--end", default="2026-06-26T04:30:00Z")
    parser.add_argument("--formation-days-values", default="30,45,60,90,120")
    parser.add_argument("--top-k-values", default="1,2,3")
    parser.add_argument("--market-threshold-bps-values", default="-500,0,500,1000")
    parser.add_argument("--min-selected-formation-bps-values", default="0,500,1000,2000")
    parser.add_argument("--families", default="simple,generalized,topk_risk,no_trade")
    parser.add_argument("--complex-families", default="generalized,topk_risk")
    parser.add_argument("--min-complex-family-calibration-windows", type=int, default=12)
    parser.add_argument("--complex-family-min-edge-bps", type=float, default=0.0)
    parser.add_argument("--family-complexity-penalties", default="simple:0,generalized:300,topk_risk:100")
    parser.add_argument("--calibration-windows", type=int, default=12)
    parser.add_argument("--min-calibration-trades", type=int, default=3)
    parser.add_argument("--max-drawdown-weight", type=float, default=0.2)
    parser.add_argument("--loss-penalty-bps", type=float, default=150.0)
    parser.add_argument("--low-trade-penalty-bps", type=float, default=250.0)
    parser.add_argument("--no-trade-penalty-bps", type=float, default=0.0)
    parser.add_argument("--concentration-limit", type=float, default=0.45)
    parser.add_argument("--concentration-penalty-bps", type=float, default=1500.0)
    parser.add_argument("--min-symbol-rows", type=int, default=500000)
    parser.add_argument("--min-window-rows", type=int, default=1000)
    parser.add_argument("--roundtrip-fee-bps", type=float, default=20.0)
    parser.add_argument("--starting-cash-usdt", type=float, default=100.0)
    args = parser.parse_args()

    formation_days_values = _parse_float_values(args.formation_days_values)
    top_k_values = _parse_int_values(args.top_k_values)
    market_threshold_bps_values = _parse_float_values(args.market_threshold_bps_values)
    min_selected_formation_bps_values = _parse_float_values(args.min_selected_formation_bps_values)
    families = [family.strip() for family in args.families.split(",") if family.strip()]
    complex_families = {family.strip() for family in args.complex_families.split(",") if family.strip()}
    family_complexity_penalties = _parse_penalties(args.family_complexity_penalties)

    candles = load_compact_candles(args.candle_dir, interval=args.interval)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    stats = _build_window_symbol_stats(
        candles,
        formation_days_values=formation_days_values,
        start=args.start,
        end=args.end,
        min_symbol_rows=args.min_symbol_rows,
        min_window_rows=args.min_window_rows,
    )
    candidates = _build_candidates(
        stats,
        top_k_values=top_k_values,
        market_threshold_bps_values=market_threshold_bps_values,
        min_selected_formation_bps_values=min_selected_formation_bps_values,
        roundtrip_fee_bps=args.roundtrip_fee_bps,
    )
    selected = _causal_meta_select(
        candidates,
        families=families,
        complex_families=complex_families,
        min_complex_family_calibration_windows=args.min_complex_family_calibration_windows,
        complex_family_min_edge_bps=args.complex_family_min_edge_bps,
        calibration_windows=args.calibration_windows,
        min_calibration_trades=args.min_calibration_trades,
        max_drawdown_weight=args.max_drawdown_weight,
        loss_penalty_bps=args.loss_penalty_bps,
        low_trade_penalty_bps=args.low_trade_penalty_bps,
        no_trade_penalty_bps=args.no_trade_penalty_bps,
        concentration_limit=args.concentration_limit,
        concentration_penalty_bps=args.concentration_penalty_bps,
        family_complexity_penalties=family_complexity_penalties,
    )
    summary = _summarize(selected, starting_cash=args.starting_cash_usdt)
    equity_rows = summary.pop("equity_rows")

    args.out.mkdir(parents=True, exist_ok=True)
    stats_path = args.out / "window_symbol_stats.csv"
    candidates_path = args.out / "candidate_policy_rows.csv"
    selected_path = args.out / "causal_meta_selected_rows.csv"
    equity_path = args.out / "causal_meta_equity.csv"
    stats.to_csv(stats_path, index=False)
    candidates.to_csv(candidates_path, index=False)
    selected.to_csv(selected_path, index=False)
    pd.DataFrame(equity_rows).to_csv(equity_path, index=False)

    payload = {
        "status": "research_only_causal_rotation_meta_selector",
        "note": (
            "Spot-only monthly meta-selector. Chooses among simple, generalized, top-k risk, and no-trade "
            "using prior monthly windows only. Rows are research/paper artifacts only."
        ),
        "config": vars(args)
        | {
            "candle_dir": str(args.candle_dir),
            "out": str(args.out),
            "formation_days_values": formation_days_values,
            "top_k_values": top_k_values,
            "market_threshold_bps_values": market_threshold_bps_values,
            "min_selected_formation_bps_values": min_selected_formation_bps_values,
            "families": families,
            "complex_families": sorted(complex_families),
            "family_complexity_penalties": family_complexity_penalties,
        },
        "summary": summary,
        "chosen_family_counts": _string_counts(selected["chosen_family"]),
        "selected_symbol_counts": _string_counts(selected.loc[selected["rule_trade"], "selected_symbol"]),
        "artifacts": {
            "window_symbol_stats_csv": str(stats_path),
            "candidate_policy_rows_csv": str(candidates_path),
            "causal_meta_selected_rows_csv": str(selected_path),
            "causal_meta_equity_csv": str(equity_path),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

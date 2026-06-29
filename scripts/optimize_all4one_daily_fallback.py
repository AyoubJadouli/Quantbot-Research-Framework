from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbot.research.all4one import All4OneConfig, _add_symbol_features_and_labels
from quantbot.research.volume_perturbation import load_compact_candles
from test_all4one_dl_cascade import _build_candle_lookup, _equal_weight_hold_bps, _summarize_trades


def _float_grid(raw: str) -> tuple[float, ...]:
    return tuple(float(value) for value in raw.split(",") if value.strip())


def _symbol_set(raw: str) -> set[str]:
    return {value.strip().upper() for value in raw.split(",") if value.strip()}


def _simulate_one(
    row: pd.Series,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    peak_window_hours: float,
    min_target_bps: float,
    max_target_bps: float,
    stop_loss_bps: float,
    min_dynamic_stop_bps: float,
    cash: float,
) -> dict[str, Any] | None:
    ts = pd.Timestamp(row["timestamp"])
    symbol = str(row["predicted_symbol"])
    frame = lookup.get(symbol)
    idx = index_lookup.get(symbol, {}).get(ts)
    peak_window_bars = max(1, int(round(peak_window_hours * 60 / config.interval_minutes)))
    if frame is None or idx is None or idx + peak_window_bars >= len(frame):
        return None
    entry_price = float(frame.at[idx, "close"])
    target_net_bps = min(
        max(float(row["predicted_peak_net_bps"]), min_target_bps),
        max_target_bps,
    )
    dynamic_stop = row.get("recommended_stop_loss_bps", np.nan)
    if not pd.isna(dynamic_stop):
        stop_loss_bps = min(stop_loss_bps, max(min_dynamic_stop_bps, float(dynamic_stop)))
    target_price = entry_price * (1.0 + (target_net_bps + config.roundtrip_fee_bps) / 10000.0)
    stop_price = entry_price * (1.0 - stop_loss_bps / 10000.0)
    exit_idx = idx + peak_window_bars
    exit_price = float(frame.at[exit_idx, "close"])
    exit_ts = frame.at[exit_idx, "timestamp"]
    exit_reason = "timeout_close"
    net_bps = (exit_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
    for future_idx in range(idx + 1, exit_idx + 1):
        if float(frame.at[future_idx, "low"]) <= stop_price:
            exit_price = stop_price
            exit_ts = frame.at[future_idx, "timestamp"]
            net_bps = -stop_loss_bps - config.roundtrip_fee_bps
            exit_reason = "stop_loss"
            break
        if float(frame.at[future_idx, "high"]) >= target_price:
            exit_price = target_price
            exit_ts = frame.at[future_idx, "timestamp"]
            net_bps = target_net_bps
            exit_reason = "target_hit"
            break
    cash_after = cash * (1.0 + net_bps / 10000.0)
    return {
        "entry_timestamp": ts,
        "exit_timestamp": exit_ts,
        "symbol": symbol,
        "tier": str(row.get("tier", "unknown")),
        "entry_price": entry_price,
        "exit_price": float(exit_price),
        "buy_probability": float(row["buy_probability"]),
        "high_mfe_probability": float(row["high_mfe_probability"]),
        "stop_hit_risk_probability": float(row["stop_hit_risk_probability"]),
        "predicted_peak_net_bps": float(row["predicted_peak_net_bps"]),
        "dynamic_stop_loss_bps": float(stop_loss_bps),
        "target_net_bps": float(target_net_bps),
        "actual_high_mfe": int(row["high_mfe"]),
        "actual_stop_hit_risk": int(row["stop_hit_risk"]),
        "actual_target_before_stop": int(row["target_before_stop"]),
        "actual_future_peak_net_bps": float(row["future_peak_net_bps"]),
        "actual_future_trough_gross_bps": float(row["future_trough_gross_bps"]),
        "net_bps": float(net_bps),
        "return_usdt": float(cash_after - cash),
        "cash_before_usdt": float(cash),
        "cash_after_usdt": float(cash_after),
        "exit_reason": exit_reason,
        "is_win": bool(net_bps > 0.0),
    }


def _run_policy(
    cascade: pd.DataFrame,
    primary: pd.DataFrame,
    fallback: pd.DataFrame,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    fallback_peak_window_hours: float,
    fallback_min_target_bps: float,
    fallback_max_target_bps: float,
    fallback_stop_loss_bps: float,
    min_dynamic_stop_bps: float,
    max_gap_hours: float,
    min_spacing_hours: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cash = config.starting_cash_usdt
    start = pd.Timestamp(cascade["timestamp"].min()).tz_convert("UTC")
    end = pd.Timestamp(cascade["timestamp"].max()).tz_convert("UTC")
    cursor = start
    last_entry: pd.Timestamp | None = None
    used: set[tuple[pd.Timestamp, str]] = set()
    while cursor <= end:
        earliest = cursor if last_entry is None else max(cursor, last_entry + pd.Timedelta(hours=min_spacing_hours))
        deadline = (start + pd.Timedelta(hours=max_gap_hours)) if last_entry is None else last_entry + pd.Timedelta(hours=max_gap_hours)
        primary_window = primary[(primary["timestamp"] >= earliest) & (primary["timestamp"] <= deadline)].sort_values("timestamp")
        if not primary_window.empty:
            pick = primary_window.iloc[0].to_dict()
            pick["tier"] = "primary"
            peak_hours = config.peak_window_hours
            min_target = config.min_exit_net_bps
            max_target = config.max_target_net_bps
            stop_loss = config.stop_loss_bps
        else:
            fallback_window = fallback[(fallback["timestamp"] >= earliest) & (fallback["timestamp"] <= deadline)]
            if fallback_window.empty:
                future = fallback[fallback["timestamp"] > earliest].sort_values("timestamp")
                if future.empty:
                    break
                pick = future.iloc[0].to_dict()
                pick["tier"] = "fallback_late"
            else:
                pick = fallback_window.sort_values("fallback_score", ascending=False).iloc[0].to_dict()
                pick["tier"] = "fallback"
            peak_hours = fallback_peak_window_hours
            min_target = fallback_min_target_bps
            max_target = fallback_max_target_bps
            stop_loss = fallback_stop_loss_bps
        pick_series = pd.Series(pick)
        key = (pd.Timestamp(pick_series["timestamp"]), str(pick_series["predicted_symbol"]))
        if key in used:
            cursor = pd.Timestamp(pick_series["timestamp"]) + pd.Timedelta(minutes=config.interval_minutes)
            continue
        trade = _simulate_one(
            pick_series,
            lookup,
            index_lookup,
            config,
            peak_window_hours=peak_hours,
            min_target_bps=min_target,
            max_target_bps=max_target,
            stop_loss_bps=stop_loss,
            min_dynamic_stop_bps=min_dynamic_stop_bps,
            cash=cash,
        )
        used.add(key)
        if trade is None:
            cursor = pd.Timestamp(pick["timestamp"]) + pd.Timedelta(minutes=config.interval_minutes)
            continue
        rows.append(trade)
        cash = float(trade["cash_after_usdt"])
        last_entry = pd.Timestamp(trade["entry_timestamp"])
        cursor = pd.Timestamp(trade["exit_timestamp"])
    trades = pd.DataFrame(rows)
    if trades.empty:
        trades["cum_net_bps"] = []
    else:
        trades["cum_net_bps"] = ((trades["cash_after_usdt"] / config.starting_cash_usdt) - 1.0) * 10000.0
    return trades


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize a primary All4One strategy plus rolling 24h fallback selector.")
    parser.add_argument("--cascade-candidates", type=Path, default=Path("labs/results/all4one_daily_coverage_allpairs_tighten_grid_v1_20260625/cascade_scored_candidates.csv"))
    parser.add_argument("--quality-predictions", type=Path)
    parser.add_argument("--avoid-predictions", type=Path)
    parser.add_argument("--primary-avoid-predictions", type=Path)
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_daily_fallback_optimizer"))
    parser.add_argument("--max-gap-hours", type=float, default=24.0)
    parser.add_argument("--min-spacing-hours", type=float, default=2.0)
    parser.add_argument("--buy-thresholds", default="0.25,0.35,0.45,0.55,0.65")
    parser.add_argument("--mfe-thresholds", default="0.30,0.40,0.50,0.60")
    parser.add_argument("--stop-thresholds", default="0.70,0.80,0.90,0.99")
    parser.add_argument("--min-predicted-bps-grid", default="60,80,100")
    parser.add_argument("--fallback-hours-grid", default="1,2,3,4")
    parser.add_argument("--fallback-stop-bps-grid", default="80,120,160,220")
    parser.add_argument("--fallback-target-bps-grid", default="60,80,120,160")
    parser.add_argument("--score-mode", choices=("base", "quality", "hybrid", "precision"), default="base")
    parser.add_argument("--primary-buy-threshold", type=float, default=0.75)
    parser.add_argument("--primary-mfe-threshold", type=float, default=0.62)
    parser.add_argument("--primary-stop-threshold", type=float, default=0.70)
    parser.add_argument("--primary-min-ret-4h-bps", type=float, default=-150.0)
    parser.add_argument("--max-avoid-probability", type=float, default=1.0)
    parser.add_argument("--max-primary-avoid-probability", type=float, default=1.0)
    parser.add_argument("--fallback-symbols", default="", help="Optional comma-separated symbol allowlist for fallback candidates.")
    args = parser.parse_args()

    config = replace(
        All4OneConfig(),
        min_exit_net_bps=100.0,
        peak_window_hours=6.0,
        max_target_net_bps=260.0,
        stop_loss_bps=260.0,
        max_trades_per_day=8,
    )
    cascade = pd.read_csv(args.cascade_candidates)
    cascade["timestamp"] = pd.to_datetime(cascade["timestamp"], utc=True)
    if args.quality_predictions:
        quality = pd.read_csv(args.quality_predictions)
        quality["timestamp"] = pd.to_datetime(quality["timestamp"], utc=True)
        quality_columns = [
            "timestamp",
            "symbol",
            "quality_target_before_stop_probability",
            "quality_high_mfe_probability",
            "quality_safe_non_stop_probability",
            "quality_positive_close_return_probability",
            "quality_composite_probability",
        ]
        cascade = cascade.merge(quality[quality_columns], on=["timestamp", "symbol"], how="left")
    if args.avoid_predictions:
        avoid = pd.read_csv(args.avoid_predictions)
        avoid["timestamp"] = pd.to_datetime(avoid["timestamp"], utc=True)
        avoid_columns = [
            "timestamp",
            "symbol",
            "avoid_any_bad_probability",
            "avoid_stop_probability",
            "avoid_weak_timeout_probability",
            "good_trade_probability",
            "avoid_trade_probability",
        ]
        cascade = cascade.merge(avoid[avoid_columns], on=["timestamp", "symbol"], how="left")
    if args.primary_avoid_predictions:
        primary_avoid = pd.read_csv(args.primary_avoid_predictions)
        primary_avoid["timestamp"] = pd.to_datetime(primary_avoid["timestamp"], utc=True)
        primary_avoid_columns = [
            "timestamp",
            "symbol",
            "avoid_any_bad_probability",
            "avoid_stop_probability",
            "avoid_weak_timeout_probability",
            "good_trade_probability",
            "avoid_trade_probability",
        ]
        cascade = cascade.merge(
            primary_avoid[primary_avoid_columns],
            on=["timestamp", "symbol"],
            how="left",
            suffixes=("", "_primary"),
        )
    primary = cascade[
        cascade["symbol"].astype(str).isin(["ZECUSDT", "TAOUSDT"])
        & (cascade["ret_4h_bps"].astype(float) >= args.primary_min_ret_4h_bps)
        & (cascade["buy_probability"].astype(float) >= args.primary_buy_threshold)
        & (cascade["high_mfe_probability"].astype(float) >= args.primary_mfe_threshold)
        & (cascade["stop_hit_risk_probability"].astype(float) <= args.primary_stop_threshold)
        & (cascade["predicted_peak_net_bps"].astype(float) >= 100.0)
    ].copy()
    if "avoid_trade_probability_primary" in primary.columns and args.max_primary_avoid_probability < 1.0:
        primary = primary[
            primary["avoid_trade_probability_primary"].fillna(0.0).astype(float)
            <= args.max_primary_avoid_probability
        ].copy()
    fallback_symbols = _symbol_set(args.fallback_symbols)
    candles = load_compact_candles(args.candle_dir, interval="5m")
    featured = pd.concat([_add_symbol_features_and_labels(group, config) for _, group in candles.groupby("symbol")], ignore_index=True)
    lookup, index_lookup = _build_candle_lookup(featured)
    hold_bps = _equal_weight_hold_bps(
        featured,
        pd.Timestamp(cascade["timestamp"].min()).tz_convert("UTC"),
        pd.Timestamp(cascade["timestamp"].max()).tz_convert("UTC"),
    )

    rows: list[dict[str, Any]] = []
    best_trades: pd.DataFrame | None = None
    best_score: tuple[float, float] | None = None
    best_name = ""
    for buy_threshold in _float_grid(args.buy_thresholds):
        for mfe_threshold in _float_grid(args.mfe_thresholds):
            for stop_threshold in _float_grid(args.stop_thresholds):
                for min_predicted in _float_grid(args.min_predicted_bps_grid):
                    fallback = cascade[
                        (cascade["buy_probability"].astype(float) >= buy_threshold)
                        & (cascade["high_mfe_probability"].astype(float) >= mfe_threshold)
                        & (cascade["stop_hit_risk_probability"].astype(float) <= stop_threshold)
                        & (cascade["predicted_peak_net_bps"].astype(float) >= min_predicted)
                    ].copy()
                    if fallback_symbols:
                        fallback = fallback[fallback["symbol"].astype(str).str.upper().isin(fallback_symbols)].copy()
                    if "avoid_trade_probability" in fallback.columns and args.max_avoid_probability < 1.0:
                        fallback = fallback[
                            fallback["avoid_trade_probability"].fillna(0.0).astype(float) <= args.max_avoid_probability
                        ].copy()
                    if len(fallback) < 50:
                        continue
                    base_score = (
                        fallback["buy_probability"].astype(float)
                        * fallback["high_mfe_probability"].astype(float)
                        * (1.0 - fallback["stop_hit_risk_probability"].astype(float))
                        * np.clip(fallback["predicted_peak_net_bps"].astype(float) / 260.0, 0.0, 1.5)
                    )
                    quality_score = (
                        fallback.get("quality_composite_probability", pd.Series(1.0, index=fallback.index)).fillna(0.5).astype(float)
                        * fallback.get("quality_positive_close_return_probability", pd.Series(1.0, index=fallback.index)).fillna(0.5).astype(float).pow(0.35)
                    )
                    avoid_penalty = (
                        1.0 - fallback.get("avoid_trade_probability", pd.Series(0.0, index=fallback.index)).fillna(0.0).astype(float)
                    ).clip(lower=0.01)
                    if args.score_mode == "quality":
                        fallback["fallback_score"] = (
                            quality_score
                            * avoid_penalty.pow(0.8)
                            * np.clip(fallback["predicted_peak_net_bps"].astype(float) / 260.0, 0.0, 1.5)
                        )
                    elif args.score_mode == "hybrid":
                        fallback["fallback_score"] = np.sqrt(base_score.clip(lower=0.0) * quality_score.clip(lower=0.0)) * avoid_penalty.pow(0.8)
                    elif args.score_mode == "precision":
                        target_quality = fallback.get(
                            "quality_target_before_stop_probability",
                            pd.Series(0.5, index=fallback.index),
                        ).fillna(0.5).astype(float)
                        mfe_quality = fallback.get(
                            "quality_high_mfe_probability",
                            pd.Series(0.5, index=fallback.index),
                        ).fillna(0.5).astype(float)
                        safe_quality = fallback.get(
                            "quality_safe_non_stop_probability",
                            pd.Series(0.5, index=fallback.index),
                        ).fillna(0.5).astype(float)
                        fallback["fallback_score"] = (
                            target_quality.pow(1.3)
                            * mfe_quality.pow(0.8)
                            * safe_quality.pow(1.8)
                            * (1.0 - fallback["stop_hit_risk_probability"].astype(float)).clip(lower=0.01).pow(1.2)
                            * avoid_penalty.pow(1.5)
                        )
                    else:
                        fallback["fallback_score"] = base_score * avoid_penalty.pow(0.8)
                    for fallback_hours in _float_grid(args.fallback_hours_grid):
                        for fallback_stop in _float_grid(args.fallback_stop_bps_grid):
                            for fallback_target in _float_grid(args.fallback_target_bps_grid):
                                trades = _run_policy(
                                    cascade,
                                    primary,
                                    fallback,
                                    lookup,
                                    index_lookup,
                                    config,
                                    fallback_peak_window_hours=fallback_hours,
                                    fallback_min_target_bps=min_predicted,
                                    fallback_max_target_bps=fallback_target,
                                    fallback_stop_loss_bps=fallback_stop,
                                    min_dynamic_stop_bps=min(80.0, fallback_stop),
                                    max_gap_hours=args.max_gap_hours,
                                    min_spacing_hours=args.min_spacing_hours,
                                )
                                summary = _summarize_trades(trades, config)
                                fallback_count = int((trades["tier"].astype(str).str.startswith("fallback")).sum()) if not trades.empty else 0
                                row = {
                                    **summary,
                                    "buy_threshold": buy_threshold,
                                    "mfe_threshold": mfe_threshold,
                                    "stop_threshold": stop_threshold,
                                    "min_predicted_bps": min_predicted,
                                    "fallback_peak_window_hours": fallback_hours,
                                    "fallback_stop_loss_bps": fallback_stop,
                                    "fallback_max_target_bps": fallback_target,
                                    "fallback_count": fallback_count,
                                    "pool_rows": int(len(fallback)),
                                }
                                rows.append(row)
                                coverage_ok = (summary["max_entry_gap_hours"] or 9999.0) <= args.max_gap_hours
                                score = (float(summary["return_bps"]) if coverage_ok else float(summary["return_bps"]) - 100000.0, -float(summary["max_entry_gap_hours"] or 9999.0))
                                if best_score is None or score > best_score:
                                    best_score = score
                                    best_trades = trades
                                    best_name = (
                                        f"b{buy_threshold:.2f}_m{mfe_threshold:.2f}_s{stop_threshold:.2f}"
                                        f"_p{min_predicted:.0f}_h{fallback_hours:.0f}_sl{fallback_stop:.0f}_t{fallback_target:.0f}"
                                    )
    frontier = pd.DataFrame(rows)
    viable = frontier[(frontier["fills"] >= 60) & (frontier["max_entry_gap_hours"] <= args.max_gap_hours)].copy()
    if not viable.empty:
        best = viable.sort_values(["return_bps", "win_rate"], ascending=[False, False]).iloc[0].to_dict()
    else:
        best = frontier.sort_values(["max_entry_gap_hours", "return_bps"], ascending=[True, False]).iloc[0].to_dict()
    args.out.mkdir(parents=True, exist_ok=True)
    frontier_path = args.out / "fallback_optimizer_frontier.csv"
    frontier.to_csv(frontier_path, index=False)
    if best_trades is not None:
        best_trades.to_csv(args.out / f"{best_name}_trades.csv", index=False)
    summary = {
        "strategy": "all4one_daily_fallback_optimizer",
        "status": "research_only_paper_test",
        "config": asdict(config),
        "coverage_constraint": {"max_gap_hours": args.max_gap_hours, "min_spacing_hours": args.min_spacing_hours},
        "score_mode": args.score_mode,
        "primary_gate": {
            "buy_threshold": args.primary_buy_threshold,
            "mfe_threshold": args.primary_mfe_threshold,
            "stop_threshold": args.primary_stop_threshold,
            "min_ret_4h_bps": args.primary_min_ret_4h_bps,
        },
        "fallback_symbols": sorted(fallback_symbols) if fallback_symbols else "all",
        "quality_predictions_csv": str(args.quality_predictions) if args.quality_predictions else None,
        "avoid_predictions_csv": str(args.avoid_predictions) if args.avoid_predictions else None,
        "primary_avoid_predictions_csv": str(args.primary_avoid_predictions) if args.primary_avoid_predictions else None,
        "max_avoid_probability": args.max_avoid_probability,
        "max_primary_avoid_probability": args.max_primary_avoid_probability,
        "benchmarks": {"equal_weight_hold_bps": hold_bps},
        "best_profile": best,
        "viable_profiles": int(len(viable)),
        "artifacts": {
            "frontier_csv": str(frontier_path),
            "best_internal_trade_csv": str(args.out / f"{best_name}_trades.csv") if best_trades is not None else None,
        },
        "note": "Research/paper simulation only. Primary champion entries are preferred; fallback entries use separately tuned horizon/stop/target.",
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"best_profile": best, "viable_profiles": int(len(viable)), "summary": str(summary_path)}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

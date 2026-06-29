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


def _merge_optional_predictions(candidates: pd.DataFrame, path: Path | None, columns: list[str]) -> pd.DataFrame:
    if path is None:
        return candidates
    predictions = pd.read_csv(path)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
    available = [column for column in columns if column in predictions.columns]
    return candidates.merge(predictions[["timestamp", "symbol", *available]], on=["timestamp", "symbol"], how="left")


def _summarize_trades_with_window(
    trades: pd.DataFrame,
    config: All4OneConfig,
    *,
    validation_start: pd.Timestamp,
    validation_end: pd.Timestamp,
    max_gap_hours: float,
) -> dict[str, Any]:
    summary = _summarize_trades(trades, config)
    validation_start = pd.Timestamp(validation_start).tz_convert("UTC")
    validation_end = pd.Timestamp(validation_end).tz_convert("UTC")
    summary["validation_start"] = validation_start.isoformat()
    summary["validation_end"] = validation_end.isoformat()
    if trades.empty:
        total_gap = (validation_end - validation_start).total_seconds() / 3600.0
        summary.update(
            {
                "leading_gap_hours": float(total_gap),
                "trailing_gap_hours": float(total_gap),
                "max_entry_gap_hours_including_boundaries": float(total_gap),
                "coverage_failed": True,
            }
        )
        return summary
    entry_times = pd.to_datetime(trades["entry_timestamp"], utc=True).sort_values()
    leading_gap = (entry_times.iloc[0] - validation_start).total_seconds() / 3600.0
    trailing_gap = (validation_end - entry_times.iloc[-1]).total_seconds() / 3600.0
    internal_gaps = entry_times.diff().dropna().dt.total_seconds() / 3600.0
    max_internal_gap = float(internal_gaps.max()) if len(internal_gaps) else 0.0
    full_max_gap = max(float(leading_gap), float(trailing_gap), max_internal_gap)
    summary.update(
        {
            "leading_gap_hours": float(leading_gap),
            "trailing_gap_hours": float(trailing_gap),
            "max_entry_gap_hours_including_boundaries": float(full_max_gap),
            "coverage_failed": bool(full_max_gap > max_gap_hours),
        }
    )
    return summary


def _ev_diagnostics(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {}
    probability_mass = trades["ev_p_target"] + trades["ev_p_stop"] + trades["ev_p_bad_timeout"]
    positive = trades["ev_bps"] > 0
    lane_rows: dict[str, Any] = {}
    for lane, group in trades.groupby("lane"):
        lane_rows[str(lane)] = {
            "fills": int(len(group)),
            "return_bps_sum": float(group["net_bps"].sum()),
            "avg_net_bps": float(group["net_bps"].mean()),
            "wins": int((group["net_bps"] > 0).sum()),
            "losses": int((group["net_bps"] <= 0).sum()),
        }
    exit_rows: dict[str, Any] = {}
    for reason, group in trades.groupby("exit_reason"):
        exit_rows[str(reason)] = {
            "fills": int(len(group)),
            "return_bps_sum": float(group["net_bps"].sum()),
            "avg_net_bps": float(group["net_bps"].mean()),
        }
    symbol_rows: dict[str, Any] = {}
    for symbol, group in trades.groupby("symbol"):
        symbol_rows[str(symbol)] = {
            "fills": int(len(group)),
            "return_bps_sum": float(group["net_bps"].sum()),
            "avg_net_bps": float(group["net_bps"].mean()),
        }
    return {
        "corr_ev_bps_net_bps": None if trades["ev_bps"].nunique() < 2 else float(trades["ev_bps"].corr(trades["net_bps"])),
        "corr_ev_score_net_bps": None if trades["ev_score"].nunique() < 2 else float(trades["ev_score"].corr(trades["net_bps"])),
        "mean_probability_mass": float(probability_mass.mean()),
        "min_probability_mass": float(probability_mass.min()),
        "max_probability_mass": float(probability_mass.max()),
        "positive_ev_trades": int(positive.sum()),
        "negative_ev_trades": int((~positive).sum()),
        "avg_net_bps_positive_ev": None if not positive.any() else float(trades.loc[positive, "net_bps"].mean()),
        "avg_net_bps_negative_ev": None if positive.all() else float(trades.loc[~positive, "net_bps"].mean()),
        "by_lane": lane_rows,
        "by_exit_reason": exit_rows,
        "by_symbol": symbol_rows,
    }


def _add_ev_columns(
    frame: pd.DataFrame,
    *,
    roundtrip_fee_bps: float,
    spread_bps: float,
    slippage_bps: float,
    primary_target_floor_bps: float,
    primary_target_cap_bps: float,
    fallback_target_bps: float,
    fallback_stop_bps: float,
    timeout_loss_bps: float,
) -> pd.DataFrame:
    out = frame.copy()
    quality_target = out.get("quality_target_before_stop_probability", out["high_mfe_probability"]).fillna(out["high_mfe_probability"])
    quality_positive = out.get("quality_positive_close_return_probability", pd.Series(0.5, index=out.index)).fillna(0.5)
    quality_safe = out.get("quality_safe_non_stop_probability", pd.Series(0.5, index=out.index)).fillna(0.5)
    avoid_stop = out.get("avoid_stop_probability", out["stop_hit_risk_probability"]).fillna(out["stop_hit_risk_probability"])
    avoid_timeout = out.get("avoid_weak_timeout_probability", pd.Series(0.0, index=out.index)).fillna(0.0)
    dynamic_stop = out.get("recommended_stop_loss_bps", pd.Series(np.nan, index=out.index))

    out["ev_p_target"] = (
        0.40 * out["buy_probability"].astype(float)
        + 0.35 * quality_target.astype(float)
        + 0.15 * out["high_mfe_probability"].astype(float)
        + 0.10 * quality_positive.astype(float)
    ).clip(0.0, 1.0)
    out["ev_p_stop"] = (
        0.45 * out["stop_hit_risk_probability"].astype(float)
        + 0.35 * avoid_stop.astype(float)
        + 0.20 * out.get("stop_260_probability", out["stop_hit_risk_probability"]).fillna(out["stop_hit_risk_probability"]).astype(float)
    ).clip(0.0, 1.0)
    out["ev_p_bad_timeout"] = (
        0.60 * avoid_timeout.astype(float)
        + 0.25 * (1.0 - quality_safe.astype(float))
        + 0.15 * (1.0 - quality_positive.astype(float))
    ).clip(0.0, 1.0)
    out["ev_expected_primary_win_bps"] = np.clip(
        out["predicted_peak_net_bps"].astype(float),
        primary_target_floor_bps,
        primary_target_cap_bps,
    )
    out["ev_expected_fallback_win_bps"] = np.minimum(
        np.clip(out["predicted_peak_net_bps"].astype(float), 0.0, primary_target_cap_bps),
        fallback_target_bps,
    )
    out["ev_primary_stop_bps"] = np.minimum(
        260.0,
        dynamic_stop.fillna(260.0).astype(float).clip(lower=140.0, upper=260.0),
    )
    out["ev_fallback_stop_bps"] = fallback_stop_bps
    total_cost_bps = roundtrip_fee_bps + spread_bps + slippage_bps
    out["ev_primary_bps"] = (
        out["ev_p_target"] * out["ev_expected_primary_win_bps"]
        - out["ev_p_stop"] * out["ev_primary_stop_bps"]
        - out["ev_p_bad_timeout"] * timeout_loss_bps
        - total_cost_bps
    )
    out["ev_fallback_bps"] = (
        out["ev_p_target"] * out["ev_expected_fallback_win_bps"]
        - out["ev_p_stop"] * out["ev_fallback_stop_bps"]
        - out["ev_p_bad_timeout"] * min(timeout_loss_bps, fallback_stop_bps * 0.55)
        - total_cost_bps
    )
    out["ev_tail_penalty"] = (out["ev_p_stop"] * 1.5 + out["ev_p_bad_timeout"]).clip(lower=0.0)
    out["ev_primary_score"] = out["ev_primary_bps"] / (1.0 + out["ev_tail_penalty"])
    out["ev_fallback_score"] = out["ev_fallback_bps"] / (1.0 + out["ev_tail_penalty"])
    return out


def _simulate_one(
    row: pd.Series,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    peak_window_hours: float,
    target_bps: float,
    stop_loss_bps: float,
    min_dynamic_stop_bps: float,
    cash: float,
) -> dict[str, Any] | None:
    ts = pd.Timestamp(row["timestamp"])
    symbol = str(row["symbol"])
    frame = lookup.get(symbol)
    idx = index_lookup.get(symbol, {}).get(ts)
    peak_window_bars = max(1, int(round(peak_window_hours * 60 / config.interval_minutes)))
    if frame is None or idx is None or idx + peak_window_bars >= len(frame):
        return None
    entry_price = float(frame.at[idx, "close"])
    dynamic_stop = row.get("recommended_stop_loss_bps", np.nan)
    if not pd.isna(dynamic_stop):
        stop_loss_bps = min(stop_loss_bps, max(min_dynamic_stop_bps, float(dynamic_stop)))
    target_price = entry_price * (1.0 + (target_bps + config.roundtrip_fee_bps) / 10000.0)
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
            net_bps = target_bps
            exit_reason = "target_hit"
            break
    cash_after = cash * (1.0 + net_bps / 10000.0)
    return {
        "entry_timestamp": ts,
        "exit_timestamp": exit_ts,
        "symbol": symbol,
        "lane": str(row["lane"]),
        "entry_price": entry_price,
        "exit_price": float(exit_price),
        "target_net_bps": float(target_bps),
        "dynamic_stop_loss_bps": float(stop_loss_bps),
        "ev_bps": float(row["ev_bps"]),
        "ev_score": float(row["ev_score"]),
        "ev_p_target": float(row["ev_p_target"]),
        "ev_p_stop": float(row["ev_p_stop"]),
        "ev_p_bad_timeout": float(row["ev_p_bad_timeout"]),
        "buy_probability": float(row["buy_probability"]),
        "high_mfe_probability": float(row["high_mfe_probability"]),
        "stop_hit_risk_probability": float(row["stop_hit_risk_probability"]),
        "predicted_peak_net_bps": float(row["predicted_peak_net_bps"]),
        "actual_future_peak_net_bps": float(row.get("future_peak_net_bps", np.nan)),
        "actual_future_trough_gross_bps": float(row.get("future_trough_gross_bps", np.nan)),
        "net_bps": float(net_bps),
        "return_usdt": float(cash_after - cash),
        "cash_before_usdt": float(cash),
        "cash_after_usdt": float(cash_after),
        "exit_reason": exit_reason,
        "is_win": bool(net_bps > 0.0),
    }


def _run_oracle_window_policy(
    candidates: pd.DataFrame,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    fallback_after_hours: float,
    min_spacing_hours: float,
    max_gap_hours: float,
    primary_peak_hours: float,
    fallback_peak_hours: float,
    primary_target_floor_bps: float,
    primary_target_cap_bps: float,
    fallback_target_bps: float,
    fallback_stop_bps: float,
    min_dynamic_stop_bps: float,
    min_primary_ev_bps: float,
    min_fallback_ev_bps: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cash = config.starting_cash_usdt
    start = pd.Timestamp(candidates["timestamp"].min()).tz_convert("UTC")
    end = pd.Timestamp(candidates["timestamp"].max()).tz_convert("UTC")
    cursor = start
    last_entry: pd.Timestamp | None = None
    used: set[tuple[pd.Timestamp, str]] = set()
    while cursor <= end:
        earliest = cursor if last_entry is None else max(cursor, last_entry + pd.Timedelta(hours=min_spacing_hours))
        primary_deadline = end if last_entry is None else last_entry + pd.Timedelta(hours=fallback_after_hours)
        hard_deadline = start + pd.Timedelta(hours=max_gap_hours) if last_entry is None else last_entry + pd.Timedelta(hours=max_gap_hours)
        primary_pool = candidates[
            (candidates["timestamp"] >= earliest)
            & (candidates["timestamp"] <= min(primary_deadline, hard_deadline))
            & (candidates["lane"] == "primary")
            & (candidates["ev_bps"] >= min_primary_ev_bps)
        ].sort_values(["ev_score", "ev_bps"], ascending=[False, False])
        if not primary_pool.empty:
            pick = primary_pool.iloc[0]
            peak_hours = primary_peak_hours
            target_bps = float(np.clip(pick["predicted_peak_net_bps"], primary_target_floor_bps, primary_target_cap_bps))
            stop_bps = 260.0
        else:
            fallback_pool = candidates[
                (candidates["timestamp"] >= earliest)
                & (candidates["timestamp"] <= hard_deadline)
                & (candidates["lane"] == "fallback")
                & (candidates["ev_bps"] >= min_fallback_ev_bps)
            ].sort_values(["ev_score", "ev_bps"], ascending=[False, False])
            if fallback_pool.empty:
                future = candidates[
                    (candidates["timestamp"] > earliest)
                    & (candidates["lane"] == "primary")
                    & (candidates["ev_bps"] >= min_primary_ev_bps)
                ].sort_values("timestamp")
                if future.empty:
                    break
                cursor = pd.Timestamp(future.iloc[0]["timestamp"])
                continue
            pick = fallback_pool.iloc[0]
            peak_hours = fallback_peak_hours
            target_bps = fallback_target_bps
            stop_bps = fallback_stop_bps
        key = (pd.Timestamp(pick["timestamp"]), str(pick["symbol"]))
        if key in used:
            cursor = pd.Timestamp(pick["timestamp"]) + pd.Timedelta(minutes=config.interval_minutes)
            continue
        trade = _simulate_one(
            pick,
            lookup,
            index_lookup,
            config,
            peak_window_hours=peak_hours,
            target_bps=target_bps,
            stop_loss_bps=stop_bps,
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


def _run_causal_bar_policy(
    candidates: pd.DataFrame,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    fallback_after_hours: float,
    min_spacing_hours: float,
    max_gap_hours: float,
    primary_peak_hours: float,
    fallback_peak_hours: float,
    primary_target_floor_bps: float,
    primary_target_cap_bps: float,
    fallback_target_bps: float,
    fallback_stop_bps: float,
    min_dynamic_stop_bps: float,
    min_primary_ev_bps: float,
    min_fallback_ev_bps: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cash = config.starting_cash_usdt
    in_position_until: pd.Timestamp | None = None
    last_entry: pd.Timestamp | None = None
    used: set[tuple[pd.Timestamp, str]] = set()
    for raw_ts, now_rows in candidates.sort_values("timestamp").groupby("timestamp", sort=True):
        ts = pd.Timestamp(raw_ts).tz_convert("UTC")
        if in_position_until is not None and ts < in_position_until:
            continue
        hours_since_entry = float("inf") if last_entry is None else (ts - last_entry).total_seconds() / 3600.0
        if hours_since_entry < min_spacing_hours:
            continue
        primary_now = now_rows[
            (now_rows["lane"] == "primary")
            & (now_rows["ev_bps"] >= min_primary_ev_bps)
        ].sort_values(["ev_score", "ev_bps"], ascending=[False, False])
        fallback_allowed = last_entry is None or hours_since_entry >= fallback_after_hours or hours_since_entry >= max_gap_hours
        fallback_now = now_rows[
            (now_rows["lane"] == "fallback")
            & (now_rows["ev_bps"] >= min_fallback_ev_bps)
        ].sort_values(["ev_score", "ev_bps"], ascending=[False, False])
        if not primary_now.empty:
            pick = primary_now.iloc[0]
            peak_hours = primary_peak_hours
            target_bps = float(np.clip(pick["predicted_peak_net_bps"], primary_target_floor_bps, primary_target_cap_bps))
            stop_bps = 260.0
        elif fallback_allowed and not fallback_now.empty:
            pick = fallback_now.iloc[0]
            peak_hours = fallback_peak_hours
            target_bps = fallback_target_bps
            stop_bps = fallback_stop_bps
        else:
            continue
        key = (pd.Timestamp(pick["timestamp"]), str(pick["symbol"]))
        if key in used:
            continue
        trade = _simulate_one(
            pick,
            lookup,
            index_lookup,
            config,
            peak_window_hours=peak_hours,
            target_bps=target_bps,
            stop_loss_bps=stop_bps,
            min_dynamic_stop_bps=min_dynamic_stop_bps,
            cash=cash,
        )
        used.add(key)
        if trade is None:
            continue
        rows.append(trade)
        cash = float(trade["cash_after_usdt"])
        last_entry = pd.Timestamp(trade["entry_timestamp"])
        in_position_until = pd.Timestamp(trade["exit_timestamp"])
    trades = pd.DataFrame(rows)
    if trades.empty:
        trades["cum_net_bps"] = []
    else:
        trades["cum_net_bps"] = ((trades["cash_after_usdt"] / config.starting_cash_usdt) - 1.0) * 10000.0
    return trades


def _run_policy(selector_mode: str, *args: Any, **kwargs: Any) -> pd.DataFrame:
    if selector_mode == "oracle_window":
        return _run_oracle_window_policy(*args, **kwargs)
    if selector_mode == "causal_bar":
        return _run_causal_bar_policy(*args, **kwargs)
    raise ValueError(f"Unknown selector mode: {selector_mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test an All4One expected-value candidate queue/backfill policy.")
    parser.add_argument("--cascade-candidates", type=Path, default=Path("labs/results/all4one_daily_coverage_allpairs_tighten_grid_v1_20260625/cascade_scored_candidates.csv"))
    parser.add_argument("--quality-predictions", type=Path, default=Path("labs/results/all4one_candidate_quality_ensemble_train21m_last3m_v1_20260625/validation_candidate_quality_predictions.csv"))
    parser.add_argument("--avoid-predictions", type=Path, default=Path("labs/results/all4one_avoid_trade_ensemble_fallback175_t20_s100_v1_20260625/validation_avoid_trade_predictions.csv"))
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_ev_policy_v2"))
    parser.add_argument("--primary-symbols", default="ZECUSDT,TAOUSDT")
    parser.add_argument("--blocked-symbols", default="SOLUSDT")
    parser.add_argument("--roundtrip-fee-bps", type=float, default=20.0)
    parser.add_argument("--spread-bps", type=float, default=0.0)
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--stress-slippage-grid", default="0,5,10")
    parser.add_argument("--fallback-after-hours", type=float, default=18.0)
    parser.add_argument("--max-gap-hours", type=float, default=24.0)
    parser.add_argument("--min-spacing-hours", type=float, default=2.0)
    parser.add_argument("--primary-peak-hours", type=float, default=6.0)
    parser.add_argument("--fallback-peak-hours", type=float, default=1.25)
    parser.add_argument("--primary-target-floor-bps", type=float, default=100.0)
    parser.add_argument("--primary-target-cap-bps", type=float, default=260.0)
    parser.add_argument("--fallback-target-bps", type=float, default=40.0)
    parser.add_argument("--fallback-stop-bps", type=float, default=100.0)
    parser.add_argument("--timeout-loss-bps", type=float, default=45.0)
    parser.add_argument("--primary-buy-threshold", type=float, default=0.75)
    parser.add_argument("--primary-mfe-threshold", type=float, default=0.62)
    parser.add_argument("--primary-stop-threshold", type=float, default=0.70)
    parser.add_argument("--primary-min-ret-4h-bps", type=float, default=-150.0)
    parser.add_argument("--fallback-buy-threshold", type=float, default=0.15)
    parser.add_argument("--fallback-mfe-threshold", type=float, default=0.45)
    parser.add_argument("--fallback-stop-threshold", type=float, default=0.90)
    parser.add_argument("--fallback-min-predicted-bps", type=float, default=5.0)
    parser.add_argument("--min-primary-ev-grid", default="-20,0,20,40")
    parser.add_argument("--min-fallback-ev-grid", default="-30,-10,0,10")
    parser.add_argument("--min-primary-score-grid", default="-999")
    parser.add_argument("--min-fallback-score-grid", default="-999")
    parser.add_argument("--selector-mode", choices=("causal_bar", "oracle_window"), default="causal_bar")
    args = parser.parse_args()

    base_config = replace(
        All4OneConfig(),
        roundtrip_fee_bps=args.roundtrip_fee_bps + args.spread_bps + args.slippage_bps,
        min_exit_net_bps=args.primary_target_floor_bps,
        peak_window_hours=args.primary_peak_hours,
        max_target_net_bps=args.primary_target_cap_bps,
        stop_loss_bps=260.0,
        max_trades_per_day=8,
    )
    candidates = pd.read_csv(args.cascade_candidates)
    candidates["timestamp"] = pd.to_datetime(candidates["timestamp"], utc=True)
    validation_start = pd.Timestamp(candidates["timestamp"].min()).tz_convert("UTC")
    validation_end = pd.Timestamp(candidates["timestamp"].max()).tz_convert("UTC")
    candidates = _merge_optional_predictions(
        candidates,
        args.quality_predictions,
        [
            "quality_target_before_stop_probability",
            "quality_high_mfe_probability",
            "quality_safe_non_stop_probability",
            "quality_positive_close_return_probability",
            "quality_composite_probability",
        ],
    )
    candidates = _merge_optional_predictions(
        candidates,
        args.avoid_predictions,
        [
            "avoid_any_bad_probability",
            "avoid_stop_probability",
            "avoid_weak_timeout_probability",
            "good_trade_probability",
            "avoid_trade_probability",
        ],
    )
    candidates = _add_ev_columns(
        candidates,
        roundtrip_fee_bps=args.roundtrip_fee_bps,
        spread_bps=args.spread_bps,
        slippage_bps=args.slippage_bps,
        primary_target_floor_bps=args.primary_target_floor_bps,
        primary_target_cap_bps=args.primary_target_cap_bps,
        fallback_target_bps=args.fallback_target_bps,
        fallback_stop_bps=args.fallback_stop_bps,
        timeout_loss_bps=args.timeout_loss_bps,
    )
    primary_symbols = {symbol.strip().upper() for symbol in args.primary_symbols.split(",") if symbol.strip()}
    blocked_symbols = {symbol.strip().upper() for symbol in args.blocked_symbols.split(",") if symbol.strip()}
    primary = candidates[
        candidates["symbol"].astype(str).str.upper().isin(primary_symbols)
        & (candidates["ret_4h_bps"].astype(float) >= args.primary_min_ret_4h_bps)
        & (candidates["buy_probability"].astype(float) >= args.primary_buy_threshold)
        & (candidates["high_mfe_probability"].astype(float) >= args.primary_mfe_threshold)
        & (candidates["stop_hit_risk_probability"].astype(float) <= args.primary_stop_threshold)
        & (candidates["predicted_peak_net_bps"].astype(float) >= args.primary_target_floor_bps)
    ].copy()
    primary["lane"] = "primary"
    primary["ev_bps"] = primary["ev_primary_bps"]
    primary["ev_score"] = primary["ev_primary_score"]
    fallback = candidates[
        ~candidates["symbol"].astype(str).str.upper().isin(blocked_symbols)
        & (candidates["buy_probability"].astype(float) >= args.fallback_buy_threshold)
        & (candidates["high_mfe_probability"].astype(float) >= args.fallback_mfe_threshold)
        & (candidates["stop_hit_risk_probability"].astype(float) <= args.fallback_stop_threshold)
        & (candidates["predicted_peak_net_bps"].astype(float) >= args.fallback_min_predicted_bps)
    ].copy()
    fallback["lane"] = "fallback"
    fallback["ev_bps"] = fallback["ev_fallback_bps"]
    fallback["ev_score"] = fallback["ev_fallback_score"]
    policy_candidates = pd.concat([primary, fallback], ignore_index=True).sort_values(["timestamp", "ev_score"], ascending=[True, False])

    candles = load_compact_candles(args.candle_dir, interval="5m")
    featured = pd.concat([_add_symbol_features_and_labels(group, base_config) for _, group in candles.groupby("symbol")], ignore_index=True)
    lookup, index_lookup = _build_candle_lookup(featured)
    hold_bps = _equal_weight_hold_bps(
        featured,
        pd.Timestamp(candidates["timestamp"].min()).tz_convert("UTC"),
        pd.Timestamp(candidates["timestamp"].max()).tz_convert("UTC"),
    )

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, pd.DataFrame] = {}
    for min_primary_ev in _float_grid(args.min_primary_ev_grid):
        for min_fallback_ev in _float_grid(args.min_fallback_ev_grid):
            for min_primary_score in _float_grid(args.min_primary_score_grid):
                for min_fallback_score in _float_grid(args.min_fallback_score_grid):
                    profile_key = f"pe{min_primary_ev:g}_fe{min_fallback_ev:g}_ps{min_primary_score:g}_fs{min_fallback_score:g}"
                    subset = policy_candidates[
                        (
                            (policy_candidates["lane"] == "primary")
                            & (policy_candidates["ev_score"] >= min_primary_score)
                        )
                        | (
                            (policy_candidates["lane"] == "fallback")
                            & (policy_candidates["ev_score"] >= min_fallback_score)
                        )
                    ].copy()
                    trades = _run_policy(
                        args.selector_mode,
                        subset,
                        lookup,
                        index_lookup,
                        base_config,
                        fallback_after_hours=args.fallback_after_hours,
                        min_spacing_hours=args.min_spacing_hours,
                        max_gap_hours=args.max_gap_hours,
                        primary_peak_hours=args.primary_peak_hours,
                        fallback_peak_hours=args.fallback_peak_hours,
                        primary_target_floor_bps=args.primary_target_floor_bps,
                        primary_target_cap_bps=args.primary_target_cap_bps,
                        fallback_target_bps=args.fallback_target_bps,
                        fallback_stop_bps=args.fallback_stop_bps,
                        min_dynamic_stop_bps=140.0,
                        min_primary_ev_bps=min_primary_ev,
                        min_fallback_ev_bps=min_fallback_ev,
                    )
                    trades_by_key[profile_key] = trades
                    summary = _summarize_trades_with_window(
                        trades,
                        base_config,
                        validation_start=validation_start,
                        validation_end=validation_end,
                        max_gap_hours=args.max_gap_hours,
                    )
                    row = {
                        **summary,
                        "profile_key": profile_key,
                        "min_primary_ev_bps": min_primary_ev,
                        "min_fallback_ev_bps": min_fallback_ev,
                        "min_primary_score": min_primary_score,
                        "min_fallback_score": min_fallback_score,
                        "primary_count": int((trades["lane"] == "primary").sum()) if not trades.empty else 0,
                        "fallback_count": int((trades["lane"] == "fallback").sum()) if not trades.empty else 0,
                    }
                    rows.append(row)

    frontier = pd.DataFrame(rows)
    viable = frontier[
        (frontier["fills"] >= 60)
        & (frontier["max_entry_gap_hours_including_boundaries"] <= args.max_gap_hours)
    ].copy()
    if not viable.empty:
        best = viable.sort_values(["return_bps", "win_rate"], ascending=[False, False]).iloc[0].to_dict()
    else:
        best = frontier.sort_values(["max_entry_gap_hours_including_boundaries", "return_bps"], ascending=[True, False]).iloc[0].to_dict()
    best_key = str(best["profile_key"])
    best_trades = trades_by_key[best_key]

    args.out.mkdir(parents=True, exist_ok=True)
    frontier_path = args.out / "ev_policy_frontier.csv"
    frontier.to_csv(frontier_path, index=False)
    best_trades_path = args.out / f"{best_key}_trades.csv"
    best_trades.to_csv(best_trades_path, index=False)

    stress_rows: list[dict[str, Any]] = []
    for stress_slippage in _float_grid(args.stress_slippage_grid):
        stress_config = replace(base_config, roundtrip_fee_bps=args.roundtrip_fee_bps + args.spread_bps + stress_slippage)
        stress_candidates = _add_ev_columns(
            candidates,
            roundtrip_fee_bps=args.roundtrip_fee_bps,
            spread_bps=args.spread_bps,
            slippage_bps=stress_slippage,
            primary_target_floor_bps=args.primary_target_floor_bps,
            primary_target_cap_bps=args.primary_target_cap_bps,
            fallback_target_bps=args.fallback_target_bps,
            fallback_stop_bps=args.fallback_stop_bps,
            timeout_loss_bps=args.timeout_loss_bps,
        )
        stress_primary = stress_candidates[
            stress_candidates["symbol"].astype(str).str.upper().isin(primary_symbols)
            & (stress_candidates["ret_4h_bps"].astype(float) >= args.primary_min_ret_4h_bps)
            & (stress_candidates["buy_probability"].astype(float) >= args.primary_buy_threshold)
            & (stress_candidates["high_mfe_probability"].astype(float) >= args.primary_mfe_threshold)
            & (stress_candidates["stop_hit_risk_probability"].astype(float) <= args.primary_stop_threshold)
            & (stress_candidates["predicted_peak_net_bps"].astype(float) >= args.primary_target_floor_bps)
        ].copy()
        stress_primary["lane"] = "primary"
        stress_primary["ev_bps"] = stress_primary["ev_primary_bps"]
        stress_primary["ev_score"] = stress_primary["ev_primary_score"]
        stress_fallback = stress_candidates[
            ~stress_candidates["symbol"].astype(str).str.upper().isin(blocked_symbols)
            & (stress_candidates["buy_probability"].astype(float) >= args.fallback_buy_threshold)
            & (stress_candidates["high_mfe_probability"].astype(float) >= args.fallback_mfe_threshold)
            & (stress_candidates["stop_hit_risk_probability"].astype(float) <= args.fallback_stop_threshold)
            & (stress_candidates["predicted_peak_net_bps"].astype(float) >= args.fallback_min_predicted_bps)
        ].copy()
        stress_fallback["lane"] = "fallback"
        stress_fallback["ev_bps"] = stress_fallback["ev_fallback_bps"]
        stress_fallback["ev_score"] = stress_fallback["ev_fallback_score"]
        stress_policy = pd.concat([stress_primary, stress_fallback], ignore_index=True)
        stress_trades = _run_policy(
            args.selector_mode,
            stress_policy,
            lookup,
            index_lookup,
            stress_config,
            fallback_after_hours=args.fallback_after_hours,
            min_spacing_hours=args.min_spacing_hours,
            max_gap_hours=args.max_gap_hours,
            primary_peak_hours=args.primary_peak_hours,
            fallback_peak_hours=args.fallback_peak_hours,
            primary_target_floor_bps=args.primary_target_floor_bps,
            primary_target_cap_bps=args.primary_target_cap_bps,
            fallback_target_bps=args.fallback_target_bps,
            fallback_stop_bps=args.fallback_stop_bps,
            min_dynamic_stop_bps=140.0,
            min_primary_ev_bps=float(best["min_primary_ev_bps"]),
            min_fallback_ev_bps=float(best["min_fallback_ev_bps"]),
        )
        stress_summary = _summarize_trades_with_window(
            stress_trades,
            stress_config,
            validation_start=validation_start,
            validation_end=validation_end,
            max_gap_hours=args.max_gap_hours,
        )
        stress_rows.append({"stress_slippage_bps": stress_slippage, **stress_summary})
    stress = pd.DataFrame(stress_rows)
    stress_path = args.out / "ev_policy_cost_stress.csv"
    stress.to_csv(stress_path, index=False)

    summary = {
        "strategy": "all4one_ev_policy_v2",
        "status": "research_only_paper_test",
        "config": asdict(base_config),
        "policy": {
            "selector_mode": args.selector_mode,
            "primary_symbols": sorted(primary_symbols),
            "blocked_symbols": sorted(blocked_symbols),
            "fallback_after_hours": args.fallback_after_hours,
            "max_gap_hours": args.max_gap_hours,
            "primary_peak_hours": args.primary_peak_hours,
            "fallback_peak_hours": args.fallback_peak_hours,
            "primary_target_floor_bps": args.primary_target_floor_bps,
            "primary_target_cap_bps": args.primary_target_cap_bps,
            "fallback_target_bps": args.fallback_target_bps,
            "fallback_stop_bps": args.fallback_stop_bps,
            "primary_gate": {
                "buy_threshold": args.primary_buy_threshold,
                "mfe_threshold": args.primary_mfe_threshold,
                "stop_threshold": args.primary_stop_threshold,
                "min_ret_4h_bps": args.primary_min_ret_4h_bps,
            },
            "fallback_gate": {
                "buy_threshold": args.fallback_buy_threshold,
                "mfe_threshold": args.fallback_mfe_threshold,
                "stop_threshold": args.fallback_stop_threshold,
                "min_predicted_bps": args.fallback_min_predicted_bps,
            },
            "ev_formula": "P(target)*win - P(stop)*stop - P(bad_timeout)*timeout_loss - fees - spread - slippage, ranked by EV/(1+tail_penalty).",
        },
        "benchmarks": {"equal_weight_hold_bps": hold_bps},
        "best_profile": best,
        "ev_diagnostics": _ev_diagnostics(best_trades),
        "viable_profiles": int(len(viable)),
        "artifacts": {
            "frontier_csv": str(frontier_path),
            "best_trades_csv": str(best_trades_path) if best_trades is not None else None,
            "cost_stress_csv": str(stress_path),
        },
        "note": "Research-only EV queue/backfill policy. It does not create broker-native orders.",
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"best_profile": best, "summary": str(summary_path)}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

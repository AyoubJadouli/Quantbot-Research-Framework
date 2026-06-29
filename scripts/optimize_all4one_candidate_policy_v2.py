from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbot.research.all4one import All4OneConfig
from quantbot.research.volume_perturbation import load_compact_candles

from test_all4one_dl_cascade import _build_candle_lookup, _equal_weight_hold_bps, _simulate_trades, _summarize_trades


def _values(raw: str, cast: type = float) -> list[Any]:
    return [cast(value.strip()) for value in raw.split(",") if value.strip()]


def _clip01(series: pd.Series) -> pd.Series:
    return series.astype(float).clip(0.0, 1.0)


def _zscore(series: pd.Series) -> pd.Series:
    values = series.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    std = float(values.std())
    if std <= 1e-9:
        return values * 0.0
    return (values - float(values.mean())) / std


def _add_scores(candidates: pd.DataFrame) -> pd.DataFrame:
    scored = candidates.copy()
    scored["timestamp"] = pd.to_datetime(scored["timestamp"], utc=True)
    scored["predicted_symbol"] = scored["predicted_symbol"].astype(str)
    peak_score = (scored["predicted_peak_net_bps"].astype(float).fillna(0.0) / 260.0).clip(-1.0, 1.5)
    trough_guard = (
        scored.get("predicted_trough_gross_bps", pd.Series(0.0, index=scored.index))
        .astype(float)
        .fillna(0.0)
        / 300.0
    ).clip(-2.0, 1.0)
    ret_4h = _zscore(scored.get("ret_4h_bps", pd.Series(0.0, index=scored.index))).clip(-2.0, 2.0)
    ret_1h = _zscore(scored.get("ret_1h_bps", pd.Series(0.0, index=scored.index))).clip(-2.0, 2.0)
    volatility_rank = _clip01(scored.get("x_volatility_rank", pd.Series(0.5, index=scored.index)))
    drawdown_rank = _clip01(scored.get("x_drawdown_rank", pd.Series(0.5, index=scored.index)))
    stop_260 = scored.get("stop_260_probability", pd.Series(0.0, index=scored.index)).astype(float).fillna(0.0)

    scored["score_profit_density"] = (
        2.2 * scored["buy_probability"].astype(float)
        + 2.8 * scored["high_mfe_probability"].astype(float)
        - 2.3 * scored["stop_hit_risk_probability"].astype(float)
        - 1.4 * stop_260
        + 0.9 * peak_score
        + 0.5 * ret_4h
        + 0.2 * ret_1h
        + 0.4 * trough_guard
    )
    scored["score_loss_guard"] = (
        2.0 * scored["high_mfe_probability"].astype(float)
        + 1.2 * scored["buy_probability"].astype(float)
        + 0.8 * peak_score
        - 2.8 * scored["stop_hit_risk_probability"].astype(float)
        - 2.2 * stop_260
        + 0.6 * trough_guard
        - 0.8 * ((volatility_rank >= 0.75) & (drawdown_rank <= 0.25)).astype(float)
    )
    scored["score_momentum_recovery"] = (
        1.7 * scored["buy_probability"].astype(float)
        + 2.0 * scored["high_mfe_probability"].astype(float)
        - 1.8 * scored["stop_hit_risk_probability"].astype(float)
        - 1.0 * stop_260
        + 1.0 * peak_score
        + 0.8 * ret_4h
        - 0.4 * ((volatility_rank >= 0.80) & (drawdown_rank <= 0.20)).astype(float)
    )
    return scored


def _apply_candidate_filters(
    candidates: pd.DataFrame,
    *,
    buy_threshold: float,
    mfe_threshold: float,
    stop_threshold: float,
    stop260_threshold: float,
    min_predicted_peak: float,
    min_symbol_ret_4h_bps: float,
    min_market_ret_1h_bps: float,
    min_market_ret_4h_bps: float,
    min_market_breadth_1h: float,
    min_symbol_ret_1h_bps: float,
    min_ret_1h_rank: float,
    min_ret_4h_rank: float,
    min_position_4h_rank: float,
    block_market_1h_below_bps: float,
    block_market_4h_below_bps: float,
    block_market_breadth_below: float,
    block_symbol_1h_below_bps: float,
    block_symbol_4h_below_bps: float,
    min_score: float,
    score_column: str,
    block_vol_drawdown: bool,
    top_candidates_per_day: int,
    min_entry_timestamp: pd.Timestamp | None,
    max_entry_timestamp: pd.Timestamp | None,
    include_symbols: set[str],
    exclude_symbols: set[str],
) -> pd.DataFrame:
    accepted = candidates[
        (candidates["buy_probability"] >= buy_threshold)
        & (candidates["high_mfe_probability"] >= mfe_threshold)
        & (candidates["stop_hit_risk_probability"] <= stop_threshold)
        & (candidates["predicted_peak_net_bps"] >= min_predicted_peak)
        & (candidates[score_column] >= min_score)
    ].copy()
    if "stop_260_probability" in accepted.columns:
        accepted = accepted[accepted["stop_260_probability"].fillna(0.0) <= stop260_threshold].copy()
    if "ret_4h_bps" in accepted.columns:
        accepted = accepted[accepted["ret_4h_bps"].fillna(-9999.0) >= min_symbol_ret_4h_bps].copy()
    if "x_market_ret_1h_mean_bps" in accepted.columns:
        accepted = accepted[accepted["x_market_ret_1h_mean_bps"].fillna(-9999.0) >= min_market_ret_1h_bps].copy()
    if "x_market_ret_4h_mean_bps" in accepted.columns:
        accepted = accepted[accepted["x_market_ret_4h_mean_bps"].fillna(-9999.0) >= min_market_ret_4h_bps].copy()
    if "x_market_breadth_1h" in accepted.columns:
        accepted = accepted[accepted["x_market_breadth_1h"].fillna(0.0) >= min_market_breadth_1h].copy()
    if "ret_1h_bps" in accepted.columns:
        accepted = accepted[accepted["ret_1h_bps"].fillna(-9999.0) >= min_symbol_ret_1h_bps].copy()
    if "x_ret_1h_rank" in accepted.columns:
        accepted = accepted[accepted["x_ret_1h_rank"].fillna(0.0) >= min_ret_1h_rank].copy()
    if "x_ret_4h_rank" in accepted.columns:
        accepted = accepted[accepted["x_ret_4h_rank"].fillna(0.0) >= min_ret_4h_rank].copy()
    if "x_position_4h_rank" in accepted.columns:
        accepted = accepted[accepted["x_position_4h_rank"].fillna(0.0) >= min_position_4h_rank].copy()
    if (
        block_market_1h_below_bps > -9999.0
        and block_market_breadth_below > 0.0
        and {"x_market_ret_1h_mean_bps", "x_market_breadth_1h"}.issubset(accepted.columns)
    ):
        accepted = accepted[
            ~(
                (accepted["x_market_ret_1h_mean_bps"].fillna(-9999.0) < block_market_1h_below_bps)
                & (accepted["x_market_breadth_1h"].fillna(0.0) < block_market_breadth_below)
            )
        ].copy()
    if (
        block_market_4h_below_bps > -9999.0
        and block_market_breadth_below > 0.0
        and {"x_market_ret_4h_mean_bps", "x_market_breadth_1h"}.issubset(accepted.columns)
    ):
        accepted = accepted[
            ~(
                (accepted["x_market_ret_4h_mean_bps"].fillna(-9999.0) < block_market_4h_below_bps)
                & (accepted["x_market_breadth_1h"].fillna(0.0) < block_market_breadth_below)
            )
        ].copy()
    if (
        block_symbol_1h_below_bps > -9999.0
        and block_market_breadth_below > 0.0
        and {"ret_1h_bps", "x_market_breadth_1h"}.issubset(accepted.columns)
    ):
        accepted = accepted[
            ~(
                (accepted["ret_1h_bps"].fillna(-9999.0) < block_symbol_1h_below_bps)
                & (accepted["x_market_breadth_1h"].fillna(0.0) < block_market_breadth_below)
            )
        ].copy()
    if (
        block_symbol_4h_below_bps > -9999.0
        and block_market_breadth_below > 0.0
        and {"ret_4h_bps", "x_market_breadth_1h"}.issubset(accepted.columns)
    ):
        accepted = accepted[
            ~(
                (accepted["ret_4h_bps"].fillna(-9999.0) < block_symbol_4h_below_bps)
                & (accepted["x_market_breadth_1h"].fillna(0.0) < block_market_breadth_below)
            )
        ].copy()
    if include_symbols:
        accepted = accepted[accepted["predicted_symbol"].astype(str).isin(include_symbols)].copy()
    if exclude_symbols:
        accepted = accepted[~accepted["predicted_symbol"].astype(str).isin(exclude_symbols)].copy()
    if min_entry_timestamp is not None:
        accepted = accepted[accepted["timestamp"] >= min_entry_timestamp].copy()
    if max_entry_timestamp is not None:
        accepted = accepted[accepted["timestamp"] <= max_entry_timestamp].copy()
    if block_vol_drawdown and {"x_volatility_rank", "x_drawdown_rank"}.issubset(accepted.columns):
        accepted = accepted[
            ~((accepted["x_volatility_rank"] >= 0.80) & (accepted["x_drawdown_rank"] <= 0.20))
        ].copy()
    if top_candidates_per_day > 0 and not accepted.empty:
        accepted["candidate_day"] = pd.to_datetime(accepted["timestamp"], utc=True).dt.floor("D")
        accepted = (
            accepted.sort_values(["candidate_day", score_column], ascending=[True, False])
            .groupby("candidate_day", as_index=False, group_keys=False)
            .head(top_candidates_per_day)
            .drop(columns=["candidate_day"])
            .copy()
        )
    return accepted.sort_values("timestamp").reset_index(drop=True)


def _summarize_candidates(accepted: pd.DataFrame) -> dict[str, Any]:
    if accepted.empty:
        return {
            "candidate_rows": 0,
            "candidate_high_mfe_precision": 0.0,
            "candidate_stop_rate": 0.0,
            "candidate_target_before_stop_precision": 0.0,
        }
    return {
        "candidate_rows": int(len(accepted)),
        "candidate_high_mfe_precision": float(accepted["high_mfe"].mean()) if "high_mfe" in accepted else 0.0,
        "candidate_stop_rate": float(accepted["stop_hit_risk"].mean()) if "stop_hit_risk" in accepted else 0.0,
        "candidate_target_before_stop_precision": float(accepted["target_before_stop"].mean())
        if "target_before_stop" in accepted
        else 0.0,
    }


def _rank_summary(row: dict[str, Any], *, min_fills: int, target_fills: int) -> float:
    fills = float(row.get("fills", 0))
    low_fill_penalty = max(0.0, min_fills - fills) * 80.0
    target_fill_bonus = min(fills, target_fills) * 6.0
    loss_penalty = float(row.get("realized_loss_bps", 0.0)) * 0.28
    stop_penalty = float(row.get("stop_loss_count", 0)) * 80.0
    weak_win_penalty = max(0.0, 0.58 - float(row.get("win_rate", 0.0))) * 1500.0
    return (
        float(row.get("return_bps", 0.0))
        + target_fill_bonus
        - loss_penalty
        - stop_penalty
        - low_fill_penalty
        - weak_win_penalty
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize validation-tuned All4One candidate policies from scored candidates.")
    parser.add_argument(
        "--cascade-candidates",
        type=Path,
        default=Path("labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/cascade_scored_candidates.csv"),
    )
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_candidate_policy_v2_20260627"))
    parser.add_argument("--include-symbols", default="ZECUSDT,TAOUSDT")
    parser.add_argument("--exclude-symbols", default="")
    parser.add_argument("--score-columns", default="score_profit_density,score_loss_guard,score_momentum_recovery")
    parser.add_argument("--buy-thresholds", default="0.72,0.75,0.78,0.80")
    parser.add_argument("--mfe-thresholds", default="0.58,0.60,0.62,0.65,0.68")
    parser.add_argument("--stop-thresholds", default="0.58,0.62,0.66,0.70")
    parser.add_argument("--stop260-thresholds", default="0.92,0.94,0.96,1.00")
    parser.add_argument("--min-predicted-peaks", default="80,100,120,140")
    parser.add_argument("--min-symbol-ret-4h-bps", default="-220,-180,-150,-120,-80")
    parser.add_argument("--min-market-ret-1h-bps-values", default="-9999")
    parser.add_argument("--min-market-ret-4h-bps-values", default="-9999")
    parser.add_argument("--min-market-breadth-1h-values", default="0")
    parser.add_argument("--min-symbol-ret-1h-bps-values", default="-9999")
    parser.add_argument("--min-ret-1h-rank-values", default="0")
    parser.add_argument("--min-ret-4h-rank-values", default="0")
    parser.add_argument("--min-position-4h-rank-values", default="0")
    parser.add_argument("--block-market-1h-below-bps-values", default="-9999")
    parser.add_argument("--block-market-4h-below-bps-values", default="-9999")
    parser.add_argument("--block-market-breadth-below-values", default="0")
    parser.add_argument("--block-symbol-1h-below-bps-values", default="-9999")
    parser.add_argument("--block-symbol-4h-below-bps-values", default="-9999")
    parser.add_argument("--min-scores", default="-0.4,-0.2,0.0,0.2,0.4")
    parser.add_argument("--target-net-bps-values", default="100,120,140,180,220,260")
    parser.add_argument("--stop-loss-bps-values", default="160,180,200,220,240,260")
    parser.add_argument("--min-dynamic-stop-bps-values", default="100,120,140")
    parser.add_argument("--block-vol-drawdown-values", default="0,1")
    parser.add_argument("--top-candidates-per-day-values", default="0")
    parser.add_argument("--min-entry-timestamp")
    parser.add_argument("--max-entry-timestamp")
    parser.add_argument("--max-trades-per-day", type=int, default=8)
    parser.add_argument("--peak-window-hours", type=float, default=6.0)
    parser.add_argument("--roundtrip-fee-bps", type=float, default=20.0)
    parser.add_argument("--min-fills", type=int, default=60)
    parser.add_argument("--target-fills", type=int, default=120)
    parser.add_argument("--top-n", type=int, default=30)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    raw_candidates = pd.read_csv(args.cascade_candidates)
    candidates = _add_scores(raw_candidates)
    candles = load_compact_candles(args.candle_dir, interval=args.interval)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    lookup, index_lookup = _build_candle_lookup(candles)

    include_symbols = {symbol.strip() for symbol in args.include_symbols.split(",") if symbol.strip()}
    exclude_symbols = {symbol.strip() for symbol in args.exclude_symbols.split(",") if symbol.strip()}
    score_columns = [column.strip() for column in args.score_columns.split(",") if column.strip()]
    block_values = [bool(int(value)) for value in _values(args.block_vol_drawdown_values, int)]
    top_candidates_per_day_values = _values(args.top_candidates_per_day_values, int)
    min_entry_timestamp = pd.Timestamp(args.min_entry_timestamp).tz_convert("UTC") if args.min_entry_timestamp else None
    max_entry_timestamp = pd.Timestamp(args.max_entry_timestamp).tz_convert("UTC") if args.max_entry_timestamp else None

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, pd.DataFrame] = {}
    config_base = All4OneConfig(
        peak_window_hours=args.peak_window_hours,
        roundtrip_fee_bps=args.roundtrip_fee_bps,
        max_trades_per_day=args.max_trades_per_day,
    )
    if not candidates.empty:
        validation_start = pd.Timestamp(candidates["timestamp"].min())
        validation_end = pd.Timestamp(candidates["timestamp"].max())
    else:
        validation_start = pd.Timestamp(candles["timestamp"].min())
        validation_end = pd.Timestamp(candles["timestamp"].max())
    hold_bps = _equal_weight_hold_bps(candles[candles["symbol"].isin(include_symbols)] if include_symbols else candles, validation_start, validation_end)

    grid = product(
        score_columns,
        _values(args.buy_thresholds),
        _values(args.mfe_thresholds),
        _values(args.stop_thresholds),
        _values(args.stop260_thresholds),
        _values(args.min_predicted_peaks),
        _values(args.min_symbol_ret_4h_bps),
        _values(args.min_market_ret_1h_bps_values),
        _values(args.min_market_ret_4h_bps_values),
        _values(args.min_market_breadth_1h_values),
        _values(args.min_symbol_ret_1h_bps_values),
        _values(args.min_ret_1h_rank_values),
        _values(args.min_ret_4h_rank_values),
        _values(args.min_position_4h_rank_values),
        _values(args.block_market_1h_below_bps_values),
        _values(args.block_market_4h_below_bps_values),
        _values(args.block_market_breadth_below_values),
        _values(args.block_symbol_1h_below_bps_values),
        _values(args.block_symbol_4h_below_bps_values),
        _values(args.min_scores),
        _values(args.target_net_bps_values),
        _values(args.stop_loss_bps_values),
        _values(args.min_dynamic_stop_bps_values),
        block_values,
        top_candidates_per_day_values,
    )
    for (
        score_column,
        buy_threshold,
        mfe_threshold,
        stop_threshold,
        stop260_threshold,
        min_predicted_peak,
        min_ret_4h,
        min_market_ret_1h,
        min_market_ret_4h,
        min_market_breadth_1h,
        min_symbol_ret_1h,
        min_ret_1h_rank,
        min_ret_4h_rank,
        min_position_4h_rank,
        block_market_1h_below,
        block_market_4h_below,
        block_market_breadth_below,
        block_symbol_1h_below,
        block_symbol_4h_below,
        min_score,
        target_bps,
        stop_loss_bps,
        min_dynamic_stop_bps,
        block_vol_drawdown,
        top_candidates_per_day,
    ) in grid:
        if score_column not in candidates.columns:
            continue
        accepted = _apply_candidate_filters(
            candidates,
            buy_threshold=buy_threshold,
            mfe_threshold=mfe_threshold,
            stop_threshold=stop_threshold,
            stop260_threshold=stop260_threshold,
            min_predicted_peak=min_predicted_peak,
            min_symbol_ret_4h_bps=min_ret_4h,
            min_market_ret_1h_bps=min_market_ret_1h,
            min_market_ret_4h_bps=min_market_ret_4h,
            min_market_breadth_1h=min_market_breadth_1h,
            min_symbol_ret_1h_bps=min_symbol_ret_1h,
            min_ret_1h_rank=min_ret_1h_rank,
            min_ret_4h_rank=min_ret_4h_rank,
            min_position_4h_rank=min_position_4h_rank,
            block_market_1h_below_bps=block_market_1h_below,
            block_market_4h_below_bps=block_market_4h_below,
            block_market_breadth_below=block_market_breadth_below,
            block_symbol_1h_below_bps=block_symbol_1h_below,
            block_symbol_4h_below_bps=block_symbol_4h_below,
            min_score=min_score,
            score_column=score_column,
            block_vol_drawdown=block_vol_drawdown,
            top_candidates_per_day=top_candidates_per_day,
            min_entry_timestamp=min_entry_timestamp,
            max_entry_timestamp=max_entry_timestamp,
            include_symbols=include_symbols,
            exclude_symbols=exclude_symbols,
        )
        config = replace(
            config_base,
            max_target_net_bps=target_bps,
            stop_loss_bps=stop_loss_bps,
            min_exit_net_bps=min(100.0, target_bps),
        )
        trades = _simulate_trades(
            accepted,
            lookup,
            index_lookup,
            config,
            min_predicted_net_bps=min_predicted_peak,
            dynamic_stop_mode="tighten",
            min_dynamic_stop_bps=min_dynamic_stop_bps,
            max_dynamic_stop_probability=0.70,
            no_move_exit_bars=0,
            no_move_min_net_bps=0.0,
            profit_protect_bars=0,
            profit_protect_min_net_bps=0.0,
            profit_protect_floor_net_bps=0.0,
        )
        summary = {
            "score_column": score_column,
            "buy_threshold": buy_threshold,
            "mfe_threshold": mfe_threshold,
            "stop_threshold": stop_threshold,
            "stop260_threshold": stop260_threshold,
            "min_predicted_peak": min_predicted_peak,
            "min_symbol_ret_4h_bps": min_ret_4h,
            "min_market_ret_1h_bps": min_market_ret_1h,
            "min_market_ret_4h_bps": min_market_ret_4h,
            "min_market_breadth_1h": min_market_breadth_1h,
            "min_symbol_ret_1h_bps": min_symbol_ret_1h,
            "min_ret_1h_rank": min_ret_1h_rank,
            "min_ret_4h_rank": min_ret_4h_rank,
            "min_position_4h_rank": min_position_4h_rank,
            "block_market_1h_below_bps": block_market_1h_below,
            "block_market_4h_below_bps": block_market_4h_below,
            "block_market_breadth_below": block_market_breadth_below,
            "block_symbol_1h_below_bps": block_symbol_1h_below,
            "block_symbol_4h_below_bps": block_symbol_4h_below,
            "min_score": min_score,
            "target_net_bps": target_bps,
            "stop_loss_bps": stop_loss_bps,
            "min_dynamic_stop_bps": min_dynamic_stop_bps,
            "block_vol_drawdown": block_vol_drawdown,
            "top_candidates_per_day": top_candidates_per_day,
            "equal_weight_hold_bps": hold_bps,
            **_summarize_candidates(accepted),
            **_summarize_trades(trades, config),
        }
        summary["return_vs_equal_weight_hold_bps"] = float(summary["return_bps"] - hold_bps)
        summary["selection_score"] = _rank_summary(
            summary,
            min_fills=args.min_fills,
            target_fills=args.target_fills,
        )
        rows.append(summary)
        key = f"trial_{len(rows):06d}"
        if len(trades) and len(trades_by_key) < args.top_n * 3:
            trades_by_key[key] = trades

    frontier = pd.DataFrame(rows).sort_values(
        ["selection_score", "return_bps", "fills"],
        ascending=[False, False, False],
    )
    frontier_path = args.out / "policy_frontier.csv"
    frontier.to_csv(frontier_path, index=False)

    trade_paths: dict[str, str] = {}
    for rank, (_, row) in enumerate(frontier.head(args.top_n).iterrows(), start=1):
        accepted = _apply_candidate_filters(
            candidates,
            buy_threshold=float(row["buy_threshold"]),
            mfe_threshold=float(row["mfe_threshold"]),
            stop_threshold=float(row["stop_threshold"]),
            stop260_threshold=float(row["stop260_threshold"]),
            min_predicted_peak=float(row["min_predicted_peak"]),
            min_symbol_ret_4h_bps=float(row["min_symbol_ret_4h_bps"]),
            min_market_ret_1h_bps=float(row.get("min_market_ret_1h_bps", -9999.0)),
            min_market_ret_4h_bps=float(row.get("min_market_ret_4h_bps", -9999.0)),
            min_market_breadth_1h=float(row.get("min_market_breadth_1h", 0.0)),
            min_symbol_ret_1h_bps=float(row.get("min_symbol_ret_1h_bps", -9999.0)),
            min_ret_1h_rank=float(row.get("min_ret_1h_rank", 0.0)),
            min_ret_4h_rank=float(row.get("min_ret_4h_rank", 0.0)),
            min_position_4h_rank=float(row.get("min_position_4h_rank", 0.0)),
            block_market_1h_below_bps=float(row.get("block_market_1h_below_bps", -9999.0)),
            block_market_4h_below_bps=float(row.get("block_market_4h_below_bps", -9999.0)),
            block_market_breadth_below=float(row.get("block_market_breadth_below", 0.0)),
            block_symbol_1h_below_bps=float(row.get("block_symbol_1h_below_bps", -9999.0)),
            block_symbol_4h_below_bps=float(row.get("block_symbol_4h_below_bps", -9999.0)),
            min_score=float(row["min_score"]),
            score_column=str(row["score_column"]),
            block_vol_drawdown=bool(row["block_vol_drawdown"]),
            top_candidates_per_day=int(row["top_candidates_per_day"]),
            min_entry_timestamp=min_entry_timestamp,
            max_entry_timestamp=max_entry_timestamp,
            include_symbols=include_symbols,
            exclude_symbols=exclude_symbols,
        )
        config = replace(
            config_base,
            max_target_net_bps=float(row["target_net_bps"]),
            stop_loss_bps=float(row["stop_loss_bps"]),
            min_exit_net_bps=min(100.0, float(row["target_net_bps"])),
        )
        trades = _simulate_trades(
            accepted,
            lookup,
            index_lookup,
            config,
            min_predicted_net_bps=float(row["min_predicted_peak"]),
            dynamic_stop_mode="tighten",
            min_dynamic_stop_bps=float(row["min_dynamic_stop_bps"]),
            max_dynamic_stop_probability=0.70,
            no_move_exit_bars=0,
            no_move_min_net_bps=0.0,
            profit_protect_bars=0,
            profit_protect_min_net_bps=0.0,
            profit_protect_floor_net_bps=0.0,
        )
        trade_path = args.out / f"rank_{rank:02d}_trades.csv"
        trades.to_csv(trade_path, index=False)
        trade_paths[f"rank_{rank:02d}"] = str(trade_path)

    best = frontier.iloc[0].to_dict() if len(frontier) else {}
    summary = {
        "status": "research_only_validation_tuned",
        "note": "Validation-tuned last-3m policy optimizer over existing scored candidates; not a live-trading or promoted policy.",
        "inputs": {
            "cascade_candidates": str(args.cascade_candidates),
            "candle_dir": str(args.candle_dir),
            "interval": args.interval,
            "include_symbols": sorted(include_symbols),
            "exclude_symbols": sorted(exclude_symbols),
            "min_entry_timestamp": str(min_entry_timestamp) if min_entry_timestamp is not None else None,
            "max_entry_timestamp": str(max_entry_timestamp) if max_entry_timestamp is not None else None,
        },
        "artifacts": {
            "policy_frontier_csv": str(frontier_path),
            "top_trade_csvs": trade_paths,
        },
        "best_profile": best,
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"best_profile": best, "summary": str(summary_path)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

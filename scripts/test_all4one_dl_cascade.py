from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from quantbot.research.all4one import All4OneConfig, SYMBOL_FEATURES_5M, _add_symbol_features_and_labels
from quantbot.research.volume_perturbation import load_compact_candles


def _positive_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        classes = list(getattr(model, "classes_", []))
        if 1 in classes:
            return probabilities[:, classes.index(1)]
        return np.zeros(len(x), dtype=float)
    return model.predict(x).astype(float)


def _load_target_models(model_dir: Path) -> dict[str, Any]:
    required = {
        "high_mfe": model_dir / "high_mfe.joblib",
        "stop_hit_risk": model_dir / "stop_hit_risk.joblib",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise SystemExit(f"missing required target models: {missing}")
    return {name: joblib.load(path) for name, path in required.items()}


def _score_symbol_rows(
    labeled: pd.DataFrame,
    lstm_predictions: pd.DataFrame,
    models: dict[str, Any],
    dynamic_stop_predictions: pd.DataFrame | None = None,
    megamesh_predictions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    scored = labeled.copy()
    feature_x = scored[SYMBOL_FEATURES_5M].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    scored["high_mfe_probability"] = _positive_probability(models["high_mfe"], feature_x)
    scored["stop_hit_risk_probability"] = _positive_probability(models["stop_hit_risk"], feature_x)

    predictions = lstm_predictions.copy()
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
    scored["timestamp"] = pd.to_datetime(scored["timestamp"], utc=True)
    cascade = scored.merge(
        predictions[
            [
                "timestamp",
                "buy_probability",
                "predicted_symbol",
                "predicted_peak_net_bps",
                "buy_signal",
                "best_symbol",
                "best_future_peak_net_bps",
            ]
        ],
        on="timestamp",
        how="inner",
        suffixes=("", "_lstm"),
    )
    cascade = cascade[cascade["symbol"].astype(str) == cascade["predicted_symbol"].astype(str)].copy()
    if dynamic_stop_predictions is not None:
        stop_predictions = dynamic_stop_predictions.copy()
        stop_predictions["timestamp"] = pd.to_datetime(stop_predictions["timestamp"], utc=True)
        optional_stop_columns = [
            "bad_timeout_probability",
            "severe_loss_probability",
            "anti_loss_probability",
            "predicted_peak_net_bps_anti_loss",
        ]
        stop_columns = [
            "timestamp",
            "symbol",
            "stop_140_probability",
            "stop_180_probability",
            "stop_220_probability",
            "stop_260_probability",
            "predicted_trough_gross_bps",
            "recommended_stop_loss_bps",
        ]
        stop_columns.extend([column for column in optional_stop_columns if column in stop_predictions.columns])
        cascade = cascade.merge(stop_predictions[stop_columns], on=["timestamp", "symbol"], how="left")
    if megamesh_predictions is not None:
        mesh = megamesh_predictions.copy()
        mesh["timestamp"] = pd.to_datetime(mesh["timestamp"], utc=True)
        mesh["megamesh_rank"] = mesh.groupby("timestamp")["megamesh_probability"].rank(method="first", ascending=False)
        top_two = (
            mesh.sort_values(["timestamp", "megamesh_probability"], ascending=[True, False])
            .groupby("timestamp")["megamesh_probability"]
            .head(2)
            .groupby(mesh.sort_values(["timestamp", "megamesh_probability"], ascending=[True, False])["timestamp"])
            .agg(list)
        )
        margins = {
            timestamp: float(values[0] - values[1]) if len(values) > 1 else float(values[0])
            for timestamp, values in top_two.items()
        }
        mesh["megamesh_top_margin"] = mesh["timestamp"].map(margins).fillna(0.0)
        cascade = cascade.merge(
            mesh[
                [
                    "timestamp",
                    "symbol",
                    "all_pair_probability",
                    "pair_probability",
                    "megamesh_probability",
                    "megamesh_rank",
                    "megamesh_top_margin",
                ]
            ],
            on=["timestamp", "symbol"],
            how="left",
        )
    cascade = cascade.sort_values("timestamp").reset_index(drop=True)
    return cascade


def _build_candle_lookup(candles: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, dict[pd.Timestamp, int]]]:
    lookup = {
        symbol: frame.sort_values("timestamp").reset_index(drop=True)
        for symbol, frame in candles.groupby("symbol", sort=False)
    }
    index_lookup = {
        symbol: {pd.Timestamp(ts): idx for idx, ts in enumerate(frame["timestamp"].tolist())}
        for symbol, frame in lookup.items()
    }
    return lookup, index_lookup


def _simulate_trades(
    accepted: pd.DataFrame,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    min_predicted_net_bps: float,
    dynamic_stop_mode: str,
    min_dynamic_stop_bps: float,
    max_dynamic_stop_probability: float,
    no_move_exit_bars: int,
    no_move_min_net_bps: float,
    profit_protect_bars: int,
    profit_protect_min_net_bps: float,
    profit_protect_floor_net_bps: float,
) -> pd.DataFrame:
    cash = config.starting_cash_usdt
    next_allowed_ts = pd.Timestamp.min.tz_localize("UTC")
    trades_by_day: dict[pd.Timestamp, int] = {}
    rows: list[dict[str, Any]] = []
    for row in accepted.itertuples(index=False):
        ts = pd.Timestamp(row.timestamp)
        if ts < next_allowed_ts:
            continue
        day = ts.floor("D")
        if trades_by_day.get(day, 0) >= config.max_trades_per_day:
            continue
        symbol = str(row.predicted_symbol)
        frame = lookup.get(symbol)
        idx = index_lookup.get(symbol, {}).get(ts)
        if frame is None or idx is None or idx + config.peak_window_bars >= len(frame):
            continue
        entry_price = float(frame.at[idx, "close"])
        target_net_bps = min(
            max(float(row.predicted_peak_net_bps), min_predicted_net_bps, config.min_exit_net_bps),
            config.max_target_net_bps,
        )
        stop_loss_bps = config.stop_loss_bps
        if dynamic_stop_mode != "off" and not pd.isna(getattr(row, "recommended_stop_loss_bps", np.nan)):
            stop_260_probability = float(getattr(row, "stop_260_probability", 0.0))
            anti_loss_probability = float(getattr(row, "anti_loss_probability", 0.0))
            skip_probability = max(stop_260_probability, anti_loss_probability)
            if dynamic_stop_mode == "skip" and skip_probability >= max_dynamic_stop_probability:
                continue
            stop_loss_bps = min(stop_loss_bps, max(min_dynamic_stop_bps, float(row.recommended_stop_loss_bps)))
        target_price = entry_price * (1.0 + (target_net_bps + config.roundtrip_fee_bps) / 10000.0)
        stop_price = entry_price * (1.0 - stop_loss_bps / 10000.0)
        exit_idx = idx + config.peak_window_bars
        exit_price = float(frame.at[exit_idx, "close"])
        exit_ts = frame.at[exit_idx, "timestamp"]
        exit_reason = "timeout_close"
        net_bps = (exit_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
        for future_idx in range(idx + 1, exit_idx + 1):
            close_price = float(frame.at[future_idx, "close"])
            current_net_bps = (close_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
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
            bars_held = future_idx - idx
            if no_move_exit_bars > 0 and bars_held >= no_move_exit_bars and current_net_bps < no_move_min_net_bps:
                exit_price = close_price
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = current_net_bps
                exit_reason = "no_move_exit"
                break
            if profit_protect_bars > 0 and bars_held >= profit_protect_bars:
                max_high_so_far = float(frame.loc[idx + 1 : future_idx, "high"].max())
                max_net_so_far = (max_high_so_far / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
                if max_net_so_far >= profit_protect_min_net_bps and current_net_bps <= profit_protect_floor_net_bps:
                    exit_price = close_price
                    exit_ts = frame.at[future_idx, "timestamp"]
                    net_bps = current_net_bps
                    exit_reason = "profit_protect_exit"
                    break
        cash_before = cash
        cash = cash * (1.0 + net_bps / 10000.0)
        rows.append(
            {
                "entry_timestamp": ts,
                "exit_timestamp": exit_ts,
                "symbol": symbol,
                "entry_price": entry_price,
                "exit_price": float(exit_price),
                "buy_probability": float(row.buy_probability),
                "high_mfe_probability": float(row.high_mfe_probability),
                "stop_hit_risk_probability": float(row.stop_hit_risk_probability),
                "predicted_peak_net_bps": float(row.predicted_peak_net_bps),
                "predicted_trough_gross_bps": float(getattr(row, "predicted_trough_gross_bps", np.nan)),
                "stop_260_probability": float(getattr(row, "stop_260_probability", np.nan)),
                "anti_loss_probability": float(getattr(row, "anti_loss_probability", np.nan)),
                "bad_timeout_probability": float(getattr(row, "bad_timeout_probability", np.nan)),
                "severe_loss_probability": float(getattr(row, "severe_loss_probability", np.nan)),
                "dynamic_stop_loss_bps": float(stop_loss_bps),
                "target_net_bps": float(target_net_bps),
                "actual_high_mfe": int(row.high_mfe),
                "actual_stop_hit_risk": int(row.stop_hit_risk),
                "actual_target_before_stop": int(row.target_before_stop),
                "actual_future_peak_net_bps": float(row.future_peak_net_bps),
                "actual_future_trough_gross_bps": float(row.future_trough_gross_bps),
                "net_bps": float(net_bps),
                "return_usdt": float(cash - cash_before),
                "cash_before_usdt": float(cash_before),
                "cash_after_usdt": float(cash),
                "exit_reason": exit_reason,
                "is_win": bool(net_bps > 0.0),
            }
        )
        next_allowed_ts = pd.Timestamp(exit_ts)
        trades_by_day[day] = trades_by_day.get(day, 0) + 1
    trades = pd.DataFrame(rows)
    if trades.empty:
        trades["cum_net_bps"] = []
    else:
        trades["cum_net_bps"] = ((trades["cash_after_usdt"] / config.starting_cash_usdt) - 1.0) * 10000.0
    return trades


def _summarize_trades(trades: pd.DataFrame, config: All4OneConfig) -> dict[str, Any]:
    if trades.empty:
        return {
            "fills": 0,
            "active_trade_days": 0,
            "avg_fills_per_active_day": 0.0,
            "max_entry_gap_hours": None,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "return_bps": 0.0,
            "final_cash_usdt": config.starting_cash_usdt,
            "realized_loss_bps": 0.0,
            "stop_loss_count": 0,
            "worst_trade_bps": 0.0,
            "avg_trade_bps": 0.0,
        }
    wins = int((trades["net_bps"] > 0.0).sum())
    losses = int((trades["net_bps"] <= 0.0).sum())
    final_cash = float(trades["cash_after_usdt"].iloc[-1])
    entry_times = pd.to_datetime(trades["entry_timestamp"], utc=True).sort_values()
    active_trade_days = int(entry_times.dt.floor("D").nunique())
    entry_gaps = entry_times.diff().dropna().dt.total_seconds() / 3600.0
    return {
        "fills": int(len(trades)),
        "active_trade_days": active_trade_days,
        "avg_fills_per_active_day": float(len(trades) / active_trade_days) if active_trade_days else 0.0,
        "max_entry_gap_hours": float(entry_gaps.max()) if len(entry_gaps) else 0.0,
        "wins": wins,
        "losses": losses,
        "win_rate": float(wins / len(trades)),
        "return_bps": float((final_cash / config.starting_cash_usdt - 1.0) * 10000.0),
        "final_cash_usdt": final_cash,
        "realized_loss_bps": float(-trades.loc[trades["net_bps"] < 0.0, "net_bps"].sum()),
        "stop_loss_count": int((trades["exit_reason"] == "stop_loss").sum()),
        "worst_trade_bps": float(trades["net_bps"].min()),
        "avg_trade_bps": float(trades["net_bps"].mean()),
    }


def _equal_weight_hold_bps(candles: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    returns: list[float] = []
    for _, frame in candles.groupby("symbol", sort=False):
        period = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)].sort_values("timestamp")
        if len(period) < 2:
            continue
        first = float(period["close"].iloc[0])
        last = float(period["close"].iloc[-1])
        if first > 0.0:
            returns.append((last / first - 1.0) * 10000.0)
    return float(np.mean(returns)) if returns else 0.0


def _evaluate_grid(
    cascade: pd.DataFrame,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    min_predicted_net_bps: float,
    buy_thresholds: list[float],
    mfe_thresholds: list[float],
    stop_thresholds: list[float],
    dynamic_stop_mode: str,
    min_dynamic_stop_bps: float,
    max_dynamic_stop_probability: float,
    megamesh_thresholds: list[float],
    megamesh_margin_thresholds: list[float],
    no_move_exit_bars: int,
    no_move_min_net_bps: float,
    profit_protect_bars: int,
    profit_protect_min_net_bps: float,
    profit_protect_floor_net_bps: float,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows: list[dict[str, Any]] = []
    trades_by_profile: dict[str, pd.DataFrame] = {}
    profile_defs: list[tuple[str, dict[str, float]]] = [
        ("strict", {"buy": 0.85, "mfe": 0.85, "stop": 0.20}),
        ("balanced", {"buy": 0.80, "mfe": 0.80, "stop": 0.40}),
        ("frequency", {"buy": 0.75, "mfe": 0.70, "stop": 0.60}),
    ]
    for buy_threshold in buy_thresholds:
        for mfe_threshold in mfe_thresholds:
            for stop_threshold in stop_thresholds:
                for mesh_threshold in megamesh_thresholds:
                    for margin_threshold in megamesh_margin_thresholds:
                        suffix = (
                            f"_mesh{mesh_threshold:.2f}_gap{margin_threshold:.2f}"
                            if mesh_threshold > 0.0 or margin_threshold > 0.0
                            else ""
                        )
                        profile_defs.append(
                            (
                                f"grid_b{buy_threshold:.2f}_m{mfe_threshold:.2f}_s{stop_threshold:.2f}{suffix}",
                                {
                                    "buy": buy_threshold,
                                    "mfe": mfe_threshold,
                                    "stop": stop_threshold,
                                    "mesh": mesh_threshold,
                                    "margin": margin_threshold,
                                },
                            )
                        )
    seen: set[tuple[float, float, float, float, float]] = set()
    for name, thresholds in profile_defs:
        threshold_key = (
            thresholds["buy"],
            thresholds["mfe"],
            thresholds["stop"],
            thresholds.get("mesh", 0.0),
            thresholds.get("margin", 0.0),
        )
        if threshold_key in seen:
            continue
        seen.add(threshold_key)
        accepted = cascade[
            (cascade["buy_probability"] >= thresholds["buy"])
            & (cascade["high_mfe_probability"] >= thresholds["mfe"])
            & (cascade["stop_hit_risk_probability"] <= thresholds["stop"])
            & (cascade["predicted_peak_net_bps"] >= min_predicted_net_bps)
        ].copy()
        if thresholds.get("mesh", 0.0) > 0.0:
            accepted = accepted[accepted["megamesh_probability"].fillna(0.0) >= thresholds["mesh"]].copy()
        if thresholds.get("margin", 0.0) > 0.0:
            accepted = accepted[accepted["megamesh_top_margin"].fillna(0.0) >= thresholds["margin"]].copy()
        trades = _simulate_trades(
            accepted,
            lookup,
            index_lookup,
            config,
            min_predicted_net_bps=min_predicted_net_bps,
            dynamic_stop_mode=dynamic_stop_mode,
            min_dynamic_stop_bps=min_dynamic_stop_bps,
            max_dynamic_stop_probability=max_dynamic_stop_probability,
            no_move_exit_bars=no_move_exit_bars,
            no_move_min_net_bps=no_move_min_net_bps,
            profit_protect_bars=profit_protect_bars,
            profit_protect_min_net_bps=profit_protect_min_net_bps,
            profit_protect_floor_net_bps=profit_protect_floor_net_bps,
        )
        trades_by_profile[name] = trades
        summary = _summarize_trades(trades, config)
        rows.append(
            {
                "profile": name,
                "buy_threshold": thresholds["buy"],
                "mfe_threshold": thresholds["mfe"],
                "max_stop_probability": thresholds["stop"],
                "megamesh_threshold": thresholds.get("mesh", 0.0),
                "megamesh_margin_threshold": thresholds.get("margin", 0.0),
                "candidate_rows": int(len(accepted)),
                "candidate_high_mfe_precision": float(accepted["high_mfe"].mean()) if len(accepted) else 0.0,
                "candidate_stop_rate": float(accepted["stop_hit_risk"].mean()) if len(accepted) else 0.0,
                "candidate_target_before_stop_precision": float(accepted["target_before_stop"].mean()) if len(accepted) else 0.0,
                **summary,
            }
        )
    return pd.DataFrame(rows), trades_by_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-test the All4One DL cascade: stop-risk -> high-MFE -> multi-pair ranker.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--labeled", type=Path, default=Path("labs/results/all4one_outcome_targets_last3m_20260624/validation_labeled_ohlcv_indicators.csv"))
    parser.add_argument("--target-model-dir", type=Path, default=Path("labs/results/all4one_outcome_targets_last3m_20260624/models"))
    parser.add_argument("--lstm-predictions", type=Path, default=Path("labs/results/all4one_multipair_lstm_best_min_focal_precision_v3_20260625/validation_predictions.csv"))
    parser.add_argument("--dynamic-stop-predictions", type=Path)
    parser.add_argument("--megamesh-predictions", type=Path)
    parser.add_argument("--dynamic-stop-mode", choices=("off", "tighten", "skip"), default="off")
    parser.add_argument("--min-dynamic-stop-bps", type=float, default=120.0)
    parser.add_argument("--max-dynamic-stop-probability", type=float, default=0.70)
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_dl_cascade_v1_20260625"))
    parser.add_argument("--min-predicted-net-bps", type=float, default=100.0)
    parser.add_argument("--peak-window-hours", type=float, default=6.0)
    parser.add_argument("--max-target-net-bps", type=float, default=260.0)
    parser.add_argument("--stop-loss-bps", type=float, default=260.0)
    parser.add_argument("--max-trades-per-day", type=int, default=8)
    parser.add_argument("--buy-thresholds", default="0.65,0.70,0.75,0.80,0.85")
    parser.add_argument("--mfe-thresholds", default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85")
    parser.add_argument("--stop-thresholds", default="0.20,0.30,0.40,0.50,0.60,0.70")
    parser.add_argument("--megamesh-thresholds", default="0.0")
    parser.add_argument("--megamesh-margin-thresholds", default="0.0")
    parser.add_argument("--include-symbols", default="")
    parser.add_argument("--exclude-symbols", default="")
    parser.add_argument("--min-market-ret-1h-bps", type=float)
    parser.add_argument("--min-market-ret-4h-bps", type=float)
    parser.add_argument("--min-market-breadth-1h", type=float)
    parser.add_argument("--min-symbol-ret-1h-bps", type=float)
    parser.add_argument("--min-symbol-ret-4h-bps", type=float)
    parser.add_argument("--min-entry-timestamp")
    parser.add_argument("--max-entry-timestamp")
    parser.add_argument("--no-move-exit-bars", type=int, default=0)
    parser.add_argument("--no-move-min-net-bps", type=float, default=0.0)
    parser.add_argument("--profit-protect-bars", type=int, default=0)
    parser.add_argument("--profit-protect-min-net-bps", type=float, default=0.0)
    parser.add_argument("--profit-protect-floor-net-bps", type=float, default=0.0)
    args = parser.parse_args()

    config = replace(
        All4OneConfig(),
        min_exit_net_bps=args.min_predicted_net_bps,
        peak_window_hours=args.peak_window_hours,
        max_target_net_bps=args.max_target_net_bps,
        stop_loss_bps=args.stop_loss_bps,
        max_trades_per_day=args.max_trades_per_day,
    )
    labeled = pd.read_csv(args.labeled)
    lstm_predictions = pd.read_csv(args.lstm_predictions)
    dynamic_stop_predictions = pd.read_csv(args.dynamic_stop_predictions) if args.dynamic_stop_predictions else None
    megamesh_predictions = pd.read_csv(args.megamesh_predictions) if args.megamesh_predictions else None
    models = _load_target_models(args.target_model_dir)
    candles = load_compact_candles(args.candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].unique().tolist())
    frames = []
    for _, symbol_frame in candles.groupby("symbol"):
        frames.append(_add_symbol_features_and_labels(symbol_frame, config))
    featured_candles = pd.concat(frames, ignore_index=True)
    lookup, index_lookup = _build_candle_lookup(featured_candles)
    cascade = _score_symbol_rows(labeled, lstm_predictions, models, dynamic_stop_predictions, megamesh_predictions)
    include_symbols = {value.strip() for value in args.include_symbols.split(",") if value.strip()}
    exclude_symbols = {value.strip() for value in args.exclude_symbols.split(",") if value.strip()}
    if include_symbols:
        cascade = cascade[cascade["symbol"].astype(str).isin(include_symbols)].copy()
    if exclude_symbols:
        cascade = cascade[~cascade["symbol"].astype(str).isin(exclude_symbols)].copy()
    if args.min_market_ret_1h_bps is not None:
        cascade = cascade[cascade["x_market_ret_1h_mean_bps"].astype(float) >= args.min_market_ret_1h_bps].copy()
    if args.min_market_ret_4h_bps is not None:
        cascade = cascade[cascade["x_market_ret_4h_mean_bps"].astype(float) >= args.min_market_ret_4h_bps].copy()
    if args.min_market_breadth_1h is not None:
        cascade = cascade[cascade["x_market_breadth_1h"].astype(float) >= args.min_market_breadth_1h].copy()
    if args.min_symbol_ret_1h_bps is not None:
        cascade = cascade[cascade["ret_1h_bps"].astype(float) >= args.min_symbol_ret_1h_bps].copy()
    if args.min_symbol_ret_4h_bps is not None:
        cascade = cascade[cascade["ret_4h_bps"].astype(float) >= args.min_symbol_ret_4h_bps].copy()
    if args.min_entry_timestamp:
        cascade = cascade[cascade["timestamp"] >= pd.Timestamp(args.min_entry_timestamp).tz_convert("UTC")].copy()
    if args.max_entry_timestamp:
        cascade = cascade[cascade["timestamp"] <= pd.Timestamp(args.max_entry_timestamp).tz_convert("UTC")].copy()
    validation_start = pd.Timestamp(lstm_predictions["timestamp"].min()).tz_convert("UTC")
    validation_end = pd.Timestamp(lstm_predictions["timestamp"].max()).tz_convert("UTC")
    hold_bps = _equal_weight_hold_bps(featured_candles, validation_start, validation_end)
    frontier, trades_by_profile = _evaluate_grid(
        cascade,
        lookup,
        index_lookup,
        config,
        min_predicted_net_bps=args.min_predicted_net_bps,
        buy_thresholds=[float(value) for value in args.buy_thresholds.split(",") if value.strip()],
        mfe_thresholds=[float(value) for value in args.mfe_thresholds.split(",") if value.strip()],
        stop_thresholds=[float(value) for value in args.stop_thresholds.split(",") if value.strip()],
        dynamic_stop_mode=args.dynamic_stop_mode,
        min_dynamic_stop_bps=args.min_dynamic_stop_bps,
        max_dynamic_stop_probability=args.max_dynamic_stop_probability,
        megamesh_thresholds=[float(value) for value in args.megamesh_thresholds.split(",") if value.strip()],
        megamesh_margin_thresholds=[
            float(value) for value in args.megamesh_margin_thresholds.split(",") if value.strip()
        ],
        no_move_exit_bars=args.no_move_exit_bars,
        no_move_min_net_bps=args.no_move_min_net_bps,
        profit_protect_bars=args.profit_protect_bars,
        profit_protect_min_net_bps=args.profit_protect_min_net_bps,
        profit_protect_floor_net_bps=args.profit_protect_floor_net_bps,
    )
    viable = frontier[frontier["fills"] >= 5].copy()
    if not viable.empty:
        best = viable.sort_values(
            ["return_bps", "win_rate", "fills"],
            ascending=[False, False, False],
        ).iloc[0].to_dict()
    elif not frontier.empty:
        best = frontier.sort_values(["return_bps", "win_rate"], ascending=[False, False]).iloc[0].to_dict()
    else:
        best = None
    if best is not None:
        best["return_vs_equal_weight_hold_bps"] = float(best["return_bps"] - hold_bps)

    args.out.mkdir(parents=True, exist_ok=True)
    frontier_path = args.out / "cascade_threshold_frontier.csv"
    cascade_path = args.out / "cascade_scored_candidates.csv"
    frontier.to_csv(frontier_path, index=False)
    cascade.to_csv(cascade_path, index=False)
    trade_artifacts: dict[str, str] = {}
    for profile, trades in trades_by_profile.items():
        path = args.out / f"{profile}_trades.csv"
        trades.to_csv(path, index=False)
        trade_artifacts[profile] = str(path)
    summary = {
        "strategy": "all4one_dl_three_head_cascade",
        "status": "research_only_paper_test",
        "config": asdict(config),
        "inputs": {
            "labeled_validation_csv": str(args.labeled),
            "target_model_dir": str(args.target_model_dir),
            "lstm_predictions_csv": str(args.lstm_predictions),
            "dynamic_stop_predictions_csv": str(args.dynamic_stop_predictions) if args.dynamic_stop_predictions else None,
            "megamesh_predictions_csv": str(args.megamesh_predictions) if args.megamesh_predictions else None,
            "dynamic_stop_mode": args.dynamic_stop_mode,
            "symbols": symbols,
            "include_symbols": sorted(include_symbols),
            "exclude_symbols": sorted(exclude_symbols),
            "regime_filters": {
                "min_market_ret_1h_bps": args.min_market_ret_1h_bps,
                "min_market_ret_4h_bps": args.min_market_ret_4h_bps,
                "min_market_breadth_1h": args.min_market_breadth_1h,
                "min_symbol_ret_1h_bps": args.min_symbol_ret_1h_bps,
                "min_symbol_ret_4h_bps": args.min_symbol_ret_4h_bps,
                "min_entry_timestamp": args.min_entry_timestamp,
                "max_entry_timestamp": args.max_entry_timestamp,
                "no_move_exit_bars": args.no_move_exit_bars,
                "no_move_min_net_bps": args.no_move_min_net_bps,
                "profit_protect_bars": args.profit_protect_bars,
                "profit_protect_min_net_bps": args.profit_protect_min_net_bps,
                "profit_protect_floor_net_bps": args.profit_protect_floor_net_bps,
            },
        },
        "rows": {
            "labeled_rows": int(len(labeled)),
            "lstm_prediction_rows": int(len(lstm_predictions)),
            "cascade_symbol_rows": int(len(cascade)),
        },
        "benchmarks": {
            "equal_weight_hold_bps": hold_bps,
            "no_trade_bps": 0.0,
            "validation_start": validation_start.isoformat(),
            "validation_end": validation_end.isoformat(),
        },
        "best_profile": best,
        "profiles": frontier.to_dict(orient="records"),
        "artifacts": {
            "cascade_threshold_frontier_csv": str(frontier_path),
            "cascade_scored_candidates_csv": str(cascade_path),
            "trade_csvs": trade_artifacts,
        },
        "note": "Research/paper simulation only. The script emits CSV/JSON artifacts and never creates broker-native orders.",
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"best_profile": best, "summary": str(summary_path)}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

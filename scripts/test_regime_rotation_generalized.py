from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from quantbot.research.volume_perturbation import load_compact_candles
from test_regime_rotation_baselines import _monthly_windows, _summarize, _window_return_bps


def _compound_return_bps(returns: pd.Series) -> float:
    cash = 1.0
    for value in returns.astype(float):
        cash *= 1.0 + value / 10000.0
    return float((cash - 1.0) * 10000.0)


def _max_drawdown_bps(returns: pd.Series) -> float:
    cash = 1.0
    peak = 1.0
    max_drawdown = 0.0
    for value in returns.astype(float):
        cash *= 1.0 + value / 10000.0
        peak = max(peak, cash)
        max_drawdown = min(max_drawdown, (cash / peak - 1.0) * 10000.0)
    return float(max_drawdown)


def _parse_float_values(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def _parse_int_values(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def _build_window_symbol_stats(
    candles: pd.DataFrame,
    *,
    formation_days_values: list[float],
    start: str,
    end: str,
    min_symbol_rows: int,
    min_window_rows: int,
) -> pd.DataFrame:
    counts = candles.groupby("symbol").size()
    symbols = counts[counts >= min_symbol_rows].index.tolist()
    filtered = candles[candles["symbol"].isin(symbols)].copy()

    rows: list[dict[str, Any]] = []
    boundaries = _monthly_windows(start, end)
    symbol_frames = {str(symbol): frame.sort_values("timestamp") for symbol, frame in filtered.groupby("symbol")}

    for formation_days in formation_days_values:
        for hold_start, hold_end in zip(boundaries[:-1], boundaries[1:]):
            formation_start = hold_start - pd.Timedelta(days=formation_days)
            formation_end = hold_start
            for symbol, symbol_frame in symbol_frames.items():
                formation = symbol_frame[
                    (symbol_frame["timestamp"] >= formation_start) & (symbol_frame["timestamp"] < formation_end)
                ]
                hold = symbol_frame[(symbol_frame["timestamp"] >= hold_start) & (symbol_frame["timestamp"] < hold_end)]
                if len(formation) < min_window_rows or len(hold) < min_window_rows:
                    continue
                rows.append(
                    {
                        "formation_days": float(formation_days),
                        "hold_start": hold_start.isoformat(),
                        "hold_end": hold_end.isoformat(),
                        "symbol": symbol,
                        "formation_bps": _window_return_bps(formation),
                        "hold_bps": _window_return_bps(hold),
                    }
                )
    return pd.DataFrame(rows)


def _build_candidates(
    stats: pd.DataFrame,
    *,
    top_k_values: list[int],
    market_threshold_bps_values: list[float],
    min_selected_formation_bps_values: list[float],
    roundtrip_fee_bps: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouping = ["formation_days", "hold_start", "hold_end"]
    for (formation_days, hold_start, hold_end), group in stats.groupby(grouping):
        ranked = group.sort_values("formation_bps", ascending=False).reset_index(drop=True)
        formation_equal_weight_bps = float(group["formation_bps"].mean())
        hold_equal_weight_bps = float(group["hold_bps"].mean())
        for top_k in top_k_values:
            selected = ranked.head(top_k)
            selected_symbols = ",".join(selected["symbol"].astype(str).tolist())
            selected_formation_bps = float(selected["formation_bps"].mean())
            selected_hold_bps = float(selected["hold_bps"].mean())
            for market_threshold_bps in market_threshold_bps_values:
                for min_selected_formation_bps in min_selected_formation_bps_values:
                    trade = (
                        formation_equal_weight_bps > market_threshold_bps
                        and selected_formation_bps > min_selected_formation_bps
                    )
                    rows.append(
                        {
                            "formation_days": float(formation_days),
                            "top_k": int(top_k),
                            "market_threshold_bps": float(market_threshold_bps),
                            "min_selected_formation_bps": float(min_selected_formation_bps),
                            "hold_start": hold_start,
                            "hold_end": hold_end,
                            "formation_equal_weight_bps": formation_equal_weight_bps,
                            "hold_equal_weight_bps": hold_equal_weight_bps,
                            "selected_symbol": selected_symbols if trade else "NO_TRADE",
                            "selected_formation_bps": selected_formation_bps if trade else 0.0,
                            "selected_hold_bps": selected_hold_bps if trade else 0.0,
                            "rule_trade": bool(trade),
                            "rule_return_bps": float(selected_hold_bps - roundtrip_fee_bps) if trade else 0.0,
                        }
                    )
    return pd.DataFrame(rows).sort_values(
        ["hold_start", "formation_days", "top_k", "market_threshold_bps", "min_selected_formation_bps"]
    )


def _selection_score(
    history: pd.DataFrame,
    *,
    min_trades: int,
    max_drawdown_weight: float,
    no_trade_penalty_bps: float,
) -> float:
    trade_count = int(history["rule_trade"].sum())
    return_bps = _compound_return_bps(history["rule_return_bps"])
    drawdown_penalty = abs(_max_drawdown_bps(history["rule_return_bps"])) * max_drawdown_weight
    low_trade_penalty = max(0, min_trades - trade_count) * 250.0
    loss_penalty = int((history["rule_return_bps"] < 0).sum()) * 150.0
    no_trade_penalty = int((~history["rule_trade"].astype(bool)).sum()) * no_trade_penalty_bps
    return return_bps - drawdown_penalty - low_trade_penalty - loss_penalty - no_trade_penalty


def _causal_select(
    candidates: pd.DataFrame,
    *,
    calibration_windows: int,
    min_calibration_trades: int,
    include_no_trade_candidate: bool,
    max_drawdown_weight: float,
    no_trade_penalty_bps: float,
) -> pd.DataFrame:
    starts = sorted(candidates["hold_start"].unique().tolist())
    parameter_cols = ["formation_days", "top_k", "market_threshold_bps", "min_selected_formation_bps"]
    rows: list[dict[str, Any]] = []
    for idx, hold_start in enumerate(starts):
        if idx < calibration_windows:
            continue
        history_starts = starts[idx - calibration_windows : idx]
        history = candidates[candidates["hold_start"].isin(history_starts)].copy()
        validation = candidates[candidates["hold_start"] == hold_start].copy()
        selection_rows: list[dict[str, Any]] = []
        for parameter_values, group in history.groupby(parameter_cols):
            parameter_payload = dict(zip(parameter_cols, parameter_values, strict=True))
            selection_rows.append(
                {
                    **parameter_payload,
                    "selection_score": _selection_score(
                    group,
                    min_trades=min_calibration_trades,
                    max_drawdown_weight=max_drawdown_weight,
                    no_trade_penalty_bps=no_trade_penalty_bps,
                ),
                    "calibration_compounded_return_bps": _compound_return_bps(group["rule_return_bps"]),
                    "calibration_trades": int(group["rule_trade"].sum()),
                    "calibration_losses": int((group["rule_return_bps"] < 0).sum()),
                    "calibration_max_drawdown_bps": _max_drawdown_bps(group["rule_return_bps"]),
                }
            )
        if include_no_trade_candidate:
            selection_rows.append(
                {
                    "formation_days": 0.0,
                    "top_k": 0,
                    "market_threshold_bps": 0.0,
                    "min_selected_formation_bps": 0.0,
                    "selection_score": 0.0,
                    "calibration_compounded_return_bps": 0.0,
                    "calibration_trades": 0,
                    "calibration_losses": 0,
                    "calibration_max_drawdown_bps": 0.0,
                }
            )
        selection = pd.DataFrame(selection_rows).sort_values(
            ["selection_score", "calibration_compounded_return_bps", "calibration_trades"],
            ascending=[False, False, False],
        )
        chosen = selection.iloc[0].to_dict()
        if int(chosen["top_k"]) == 0:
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
            for col in parameter_cols:
                mask &= validation[col] == chosen[col]
            selected = validation[mask].iloc[0].to_dict()
        rows.append({**selected, **{f"chosen_{key}": value for key, value in chosen.items()}})
    return pd.DataFrame(rows)


def _parameter_counts(selected: pd.DataFrame) -> dict[str, int]:
    cols = [
        "chosen_formation_days",
        "chosen_top_k",
        "chosen_market_threshold_bps",
        "chosen_min_selected_formation_bps",
    ]
    counts: dict[str, int] = {}
    for values, count in selected[cols].value_counts().items():
        formation_days, top_k, market_threshold_bps, min_selected_formation_bps = values
        key = (
            f"formation={formation_days:g},top_k={int(top_k)},"
            f"market_threshold={market_threshold_bps:g},min_selected={min_selected_formation_bps:g}"
        )
        counts[key] = int(count)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generalized causal monthly regime-rotation policy search.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_5y_top_halal_volume_5m"))
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/regime_rotation_generalized"))
    parser.add_argument("--start", default="2021-10-01T00:00:00Z")
    parser.add_argument("--end", default="2026-06-26T04:30:00Z")
    parser.add_argument("--formation-days-values", default="30,45,60,90,120")
    parser.add_argument("--top-k-values", default="1,2,3")
    parser.add_argument("--market-threshold-bps-values", default="-500,0,500,1000")
    parser.add_argument("--min-selected-formation-bps-values", default="0,500,1000,2000")
    parser.add_argument("--calibration-windows", type=int, default=12)
    parser.add_argument("--min-calibration-trades", type=int, default=3)
    parser.add_argument("--max-drawdown-weight", type=float, default=0.2)
    parser.add_argument("--no-trade-penalty-bps", type=float, default=20.0)
    parser.add_argument("--min-symbol-rows", type=int, default=500000)
    parser.add_argument("--min-window-rows", type=int, default=1000)
    parser.add_argument("--roundtrip-fee-bps", type=float, default=20.0)
    parser.add_argument("--starting-cash-usdt", type=float, default=100.0)
    parser.add_argument("--no-no-trade-candidate", action="store_true")
    args = parser.parse_args()

    formation_days_values = _parse_float_values(args.formation_days_values)
    top_k_values = _parse_int_values(args.top_k_values)
    market_threshold_bps_values = _parse_float_values(args.market_threshold_bps_values)
    min_selected_formation_bps_values = _parse_float_values(args.min_selected_formation_bps_values)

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
    selected = _causal_select(
        candidates,
        calibration_windows=args.calibration_windows,
        min_calibration_trades=args.min_calibration_trades,
        include_no_trade_candidate=not args.no_no_trade_candidate,
        max_drawdown_weight=args.max_drawdown_weight,
        no_trade_penalty_bps=args.no_trade_penalty_bps,
    )
    summary = _summarize(selected, starting_cash=args.starting_cash_usdt)
    equity_rows = summary.pop("equity_rows")

    args.out.mkdir(parents=True, exist_ok=True)
    stats_path = args.out / "window_symbol_stats.csv"
    candidates_path = args.out / "candidate_policy_rows.csv"
    selected_path = args.out / "causal_selected_rows.csv"
    equity_path = args.out / "causal_equity.csv"
    stats.to_csv(stats_path, index=False)
    candidates.to_csv(candidates_path, index=False)
    selected.to_csv(selected_path, index=False)
    pd.DataFrame(equity_rows).to_csv(equity_path, index=False)

    payload = {
        "status": "research_only_generalized_causal_rotation",
        "note": (
            "Spot-only monthly generalized regime-rotation search. Parameters are selected using prior "
            "monthly windows only. Rows are research/paper artifacts only."
        ),
        "config": vars(args)
        | {
            "candle_dir": str(args.candle_dir),
            "out": str(args.out),
            "formation_days_values": formation_days_values,
            "top_k_values": top_k_values,
            "market_threshold_bps_values": market_threshold_bps_values,
            "min_selected_formation_bps_values": min_selected_formation_bps_values,
        },
        "summary": summary,
        "selected_symbol_counts": selected.loc[selected["rule_trade"], "selected_symbol"].value_counts().to_dict(),
        "chosen_parameter_counts": _parameter_counts(selected),
        "artifacts": {
            "window_symbol_stats_csv": str(stats_path),
            "candidate_policy_rows_csv": str(candidates_path),
            "causal_selected_rows_csv": str(selected_path),
            "causal_equity_csv": str(equity_path),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

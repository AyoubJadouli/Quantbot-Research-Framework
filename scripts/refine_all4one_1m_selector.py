#!/usr/bin/env python3
"""Validation-selected selector refinements for the 1m All4One classifier.

The model is unchanged.  This research-only runner tests a small fixed family
of causal symbol-diversification rules against the existing classifier
predictions.  Selection is frozen on March 2026 at 31 bps and then evaluated
on the untouched April-June 2026 holdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from scripts.train_all4one_1m_retrained_walkforward import RetrainConfig, _load_data, _period
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from train_all4one_1m_retrained_walkforward import RetrainConfig, _load_data, _period


POLICIES = (
    ("causal_first_or_23utc", None, None),
    ("top_score", None, None),
    ("no_repeat", 0, None),
    ("cap_3_in_7d", 7, 3),
    ("cap_2_in_5d", 5, 2),
    ("penalty_0.02_7d", 7, 0.02),
    ("penalty_0.04_7d", 7, 0.04),
)
FIXED_POLICIES = tuple((f"fixed_{hour:02d}utc", hour, None) for hour in (8, 10, 12, 14, 16, 18, 20, 22))
THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def _select(predictions: pd.DataFrame, threshold: float, policy: str, window: int | None, parameter: int | float | None, max_dip_distance_bps: float = 75.0) -> pd.DataFrame:
    all_candidates = predictions.copy()
    all_candidates["utc_day"] = all_candidates["timestamp"].dt.floor("D")
    eligible = all_candidates[(all_candidates["probability"] >= threshold) & (all_candidates["dist_low_240_bps"] <= max_dip_distance_bps)]
    selected: list[pd.Series] = []
    history: list[tuple[pd.Timestamp, str]] = []
    for day, day_rows in all_candidates.groupby("utc_day", sort=True):
        if policy.startswith("fixed_"):
            hour = int(policy.split("_")[1][:2])
            target_time = day + pd.Timedelta(hours=hour)
            at_time = day_rows[day_rows["timestamp"] == target_time]
            normal_at_time = eligible[(eligible["utc_day"] == day) & (eligible["timestamp"] == target_time)]
            pool = normal_at_time if not normal_at_time.empty else at_time
            if pool.empty:
                continue
            selected_row = pool.sort_values(["probability", "symbol"], ascending=[False, True]).iloc[0]
            selected.append(selected_row)
            history.append((day, str(selected_row["symbol"])))
            continue
        if policy == "causal_first_or_23utc":
            observed = day_rows[(day_rows["timestamp"] >= day + pd.Timedelta(hours=2)) & (day_rows["timestamp"] <= day + pd.Timedelta(hours=23))].sort_values("timestamp")
            normal_observed = eligible[(eligible["utc_day"] == day) & (eligible["timestamp"] >= day + pd.Timedelta(hours=2)) & (eligible["timestamp"] <= day + pd.Timedelta(hours=23))].sort_values("timestamp")
            if not normal_observed.empty:
                selected_row = normal_observed.iloc[0]
            elif not observed.empty:
                cutoff = observed[observed["timestamp"] == observed["timestamp"].max()]
                selected_row = cutoff.sort_values(["probability", "symbol"], ascending=[False, True]).iloc[0]
            else:
                continue
            selected.append(selected_row)
            history.append((day, str(selected_row["symbol"])))
            continue
        normal = eligible[eligible["utc_day"] == day]
        pool = normal if not normal.empty else day_rows
        after_open = pool[pool["timestamp"] >= day + pd.Timedelta(hours=2)]
        pool = after_open if not after_open.empty else pool
        if pool.empty:
            continue
        recent = [symbol for timestamp, symbol in history if window is None or timestamp >= day - pd.Timedelta(days=window)]
        if policy == "no_repeat" and recent:
            alternatives = pool[pool["symbol"] != recent[-1]]
            if not alternatives.empty:
                pool = alternatives
        elif policy == "cap_3_in_7d":
            counts = pd.Series(recent).value_counts()
            alternatives = pool[pool["symbol"].map(counts).fillna(0) < int(parameter)]
            if not alternatives.empty:
                pool = alternatives
        elif policy == "cap_2_in_5d":
            counts = pd.Series(recent).value_counts()
            alternatives = pool[pool["symbol"].map(counts).fillna(0) < int(parameter)]
            if not alternatives.empty:
                pool = alternatives
        elif policy.startswith("penalty_"):
            counts = pd.Series(recent).value_counts()
            adjusted = pool["probability"] - float(parameter) * pool["symbol"].map(counts).fillna(0)
            pool = pool.assign(_adjusted_score=adjusted)
            selected_row = pool.sort_values(["_adjusted_score", "probability", "timestamp"], ascending=[False, False, True]).iloc[0]
            selected.append(selected_row)
            history.append((day, str(selected_row["symbol"])))
            continue
        selected_row = pool.sort_values(["probability", "timestamp"], ascending=[False, True]).iloc[0]
        selected.append(selected_row)
        history.append((day, str(selected_row["symbol"])))
    if not selected:
        return pd.DataFrame(columns=predictions.columns)
    return pd.DataFrame(selected).drop(columns=["utc_day", "_adjusted_score"], errors="ignore").sort_values("timestamp")


def _simulate(predictions: pd.DataFrame, raw: pd.DataFrame, threshold: float, config: RetrainConfig, policy: str, window: int | None, parameter: int | float | None, fee_bps: float) -> tuple[dict[str, Any], pd.DataFrame]:
    selected = _select(predictions, threshold, policy, window, parameter, config.max_dip_distance_bps)
    if selected.empty:
        return {"starting_cash": 100.0, "ending_cash": 100.0, "return_bps": 0.0, "fills": 0, "trade_days": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "avg_net_bps": 0.0, "max_drawdown_bps": 0.0}, pd.DataFrame()
    lookup = {symbol: group.sort_values("timestamp").reset_index(drop=True) for symbol, group in raw.groupby("symbol")}
    indices = {symbol: {ts: idx for idx, ts in enumerate(group["timestamp"])} for symbol, group in lookup.items()}
    cash = 100.0
    next_available = pd.Timestamp.min.tz_localize("UTC")
    rows: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        decision = pd.Timestamp(row.timestamp)
        if decision < next_available:
            continue
        frame = lookup[str(row.symbol)]
        idx = indices[str(row.symbol)].get(decision)
        if idx is None or idx + config.horizon_minutes >= len(frame):
            continue
        entry_idx = idx + 1
        entry = float(frame.at[entry_idx, "open"])
        target = entry * (1.0 + config.target_gross_bps / 10_000.0)
        stop = entry * (1.0 - config.stop_loss_gross_bps / 10_000.0)
        exit_idx = min(entry_idx + config.horizon_minutes - 1, len(frame) - 1)
        reason = "timeout"
        exit_price = float(frame.at[exit_idx, "close"])
        for future_idx in range(entry_idx, exit_idx + 1):
            if float(frame.at[future_idx, "low"]) <= stop:
                exit_idx, exit_price, reason = future_idx, stop, "stop"
                break
            if float(frame.at[future_idx, "high"]) >= target:
                exit_idx, exit_price, reason = future_idx, target, "target"
                break
        net = (exit_price / entry - 1.0) * 10_000.0 - fee_bps
        before = cash
        cash *= 1.0 + net / 10_000.0
        exit_ts = pd.Timestamp(frame.at[exit_idx, "timestamp"])
        rows.append({"entry_timestamp": frame.at[entry_idx, "timestamp"], "exit_timestamp": exit_ts, "symbol": row.symbol, "decision_timestamp": decision, "entry_price": entry, "exit_price": exit_price, "probability": float(row.probability), "net_bps": net, "reason": reason, "cash_before": before, "cash_after": cash, "is_win": net > 0.0})
        next_available = exit_ts
    trades = pd.DataFrame(rows)
    if trades.empty:
        return {"starting_cash": 100.0, "ending_cash": 100.0, "return_bps": 0.0, "fills": 0, "trade_days": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "avg_net_bps": 0.0, "max_drawdown_bps": 0.0}, trades
    equity = trades["cash_after"]
    drawdown = (equity / equity.cummax() - 1.0) * 10_000.0
    wins = int(trades["is_win"].sum())
    return {"starting_cash": 100.0, "ending_cash": float(cash), "return_bps": float((cash - 100.0) * 100.0), "fills": int(len(trades)), "trade_days": int(trades["decision_timestamp"].dt.floor("D").nunique()), "wins": wins, "losses": int(len(trades) - wins), "win_rate": float(wins / len(trades)), "avg_net_bps": float(trades["net_bps"].mean()), "max_drawdown_bps": float(drawdown.min()), "exit_reasons": trades["reason"].value_counts().to_dict()}, trades


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only All4One 1m selector refinement.")
    parser.add_argument("--predictions-dir", type=Path, default=Path("labs/results/all4one-1m-forced-daily-latest-3m-20260708"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-selector-refinement-20260708"))
    parser.add_argument("--causal-only", action="store_true", help="Evaluate only the causal first-signal-or-23:00 UTC rule.")
    parser.add_argument("--fixed-only", action="store_true", help="Evaluate only fixed UTC decision times.")
    args = parser.parse_args()
    prediction_dir = args.predictions_dir
    validation = pd.read_csv(prediction_dir / "validation_predictions.csv", parse_dates=["timestamp", "label_end"])
    holdout = pd.read_csv(prediction_dir / "holdout_predictions.csv", parse_dates=["timestamp", "label_end"])
    validation = validation.rename(columns={"good_trade_probability": "probability"})
    holdout = holdout.rename(columns={"good_trade_probability": "probability"})
    raw = _load_data(["BTCUSDT", "ETHUSDT", "SOLUSDT"], pd.Timestamp("2025-02-01", tz="UTC"), pd.Timestamp("2026-07-01", tz="UTC"), args.cache_dir)
    config = RetrainConfig(train_months=12, validation_months=1, holdout_months=3, horizon_minutes=60, target_gross_bps=50.0, stop_loss_gross_bps=100.0)
    rows: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    policies = (POLICIES[0],) if args.causal_only else (FIXED_POLICIES if args.fixed_only else POLICIES)
    for policy, window_or_none, parameter in policies:
        if policy == "no_repeat":
            window, policy_parameter = None, None
        elif policy.startswith("penalty_"):
            window, policy_parameter = window_or_none, parameter
        elif policy == "top_score":
            window, policy_parameter = None, None
        else:
            window, policy_parameter = window_or_none, parameter
        for threshold in THRESHOLDS:
            result, _ = _simulate(validation, raw, threshold, config, policy, window, policy_parameter, 31.0)
            row = {"policy": policy, "threshold": threshold, "validation_fee_bps": 31.0, **result}
            rows.append(row)
            key = (result["return_bps"], result["avg_net_bps"], result["fills"])
            if selected is None or key > selected["key"]:
                selected = {"key": key, "policy": policy, "threshold": threshold, "window": window, "parameter": policy_parameter}
    if selected is None:
        raise RuntimeError("no selector result")
    chosen = selected
    holdout_costs: dict[str, Any] = {}
    chosen_trades: dict[str, pd.DataFrame] = {}
    for fee in (20.0, 31.0, 51.0):
        holdout_costs[str(fee)], chosen_trades[str(fee)] = _simulate(holdout, raw, chosen["threshold"], config, chosen["policy"], chosen["window"], chosen["parameter"], fee)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "validation_selector_grid.csv", index=False)
    for fee, trades in chosen_trades.items():
        trades.to_csv(args.out / f"holdout_trades_{int(float(fee))}bps.csv", index=False)
    summary = {"strategy": "all4one_1m_classifier_selector_refinement", "status": "RESEARCH_ONLY_NO_TRADE", "operational_action": "NO_TRADE", "paper_research_action": "FORCE_ONE_TRADE_PER_UTC_DAY", "trade_authorized": False, "selected_by": "best March validation return at 31 bps", "selected_policy": chosen["policy"], "selected_threshold": chosen["threshold"], "selected_window_days": chosen["window"], "selected_parameter": chosen["parameter"], "validation_selected_score": chosen["key"], "holdout_fee_stress": holdout_costs, "limitations": ["Uses existing three-symbol classifier predictions.", "OHLCV fills omit spread, latency, slippage, queue priority, and partial fills.", "Small selector family is selected on one validation month; holdout is not used for selection.", "Forced fallback still trades when no normal candidate passes the gate.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"validation_selector_grid": "validation_selector_grid.csv"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

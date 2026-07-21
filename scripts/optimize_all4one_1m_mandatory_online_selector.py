#!/usr/bin/env python3
"""Causal online symbol selector for mandatory-daily 1m research."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from scripts.optimize_all4one_1m_mandatory_daily import _label_fixed_rows
    from scripts.train_all4one_1m_retrained_walkforward import RetrainConfig, _load_data
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from optimize_all4one_1m_mandatory_daily import _label_fixed_rows
    from train_all4one_1m_retrained_walkforward import RetrainConfig, _load_data


@dataclass(frozen=True)
class ExitSpec:
    name: str
    horizon_minutes: int
    target_gross_bps: float
    stop_loss_gross_bps: float


HOURS = (0, 4, 8, 12, 16, 20)
EXITS = (
    ExitSpec("target50_stop100_h1", 60, 50.0, 100.0),
    ExitSpec("target80_stop120_h2", 120, 80.0, 120.0),
    ExitSpec("target100_stop150_h4", 240, 100.0, 150.0),
    ExitSpec("target150_stop200_h4", 240, 150.0, 200.0),
    ExitSpec("target150_stop200_h8", 480, 150.0, 200.0),
    ExitSpec("target200_stop250_h8", 480, 200.0, 250.0),
    ExitSpec("target240_stop300_h12", 720, 240.0, 300.0),
)
SELECTORS = (
    *(("fixed", symbol) for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")),
    *(("rolling_mean", window) for window in (1, 3, 7, 14, 30, 60)),
    *(("rolling_winrate", window) for window in (7, 14, 30)),
    *(("ewma", span) for span in (3, 7, 14, 30)),
)


def _score(history: list[float], method: str, parameter: str | int) -> float:
    if not history:
        return 0.0
    if method == "rolling_mean":
        return float(np.mean(history[-int(parameter):]))
    if method == "rolling_winrate":
        return float(np.mean(np.asarray(history[-int(parameter):]) > 11.0))
    if method == "ewma":
        return float(pd.Series(history, dtype="float64").ewm(span=int(parameter), adjust=False).mean().iloc[-1])
    return 0.0


def _select(data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, method: str, parameter: str | int) -> pd.DataFrame:
    history: dict[str, list[float]] = {symbol: [] for symbol in sorted(data["symbol"].unique())}
    selected: list[pd.Series] = []
    for timestamp, group in data.sort_values(["timestamp", "symbol"]).groupby("timestamp", sort=True):
        timestamp = pd.Timestamp(timestamp)
        if timestamp >= end:
            break
        rows = {str(row.symbol): row for row in group.itertuples(index=False)}
        if timestamp >= start:
            if method == "fixed":
                chosen_symbol = str(parameter)
            else:
                scores = {symbol: _score(history[symbol], method, parameter) for symbol in rows}
                chosen_symbol = sorted(scores, key=lambda symbol: (-scores[symbol], symbol))[0]
            chosen = group[group["symbol"] == chosen_symbol]
            if not chosen.empty:
                selected.append(chosen.iloc[0])
        # These outcomes finish before the following day's same-hour decision
        # because every configured horizon is under 24 hours.
        for symbol, row in rows.items():
            history[symbol].append(float(row.realized_label_net_bps))
    if not selected:
        return pd.DataFrame(columns=data.columns)
    return pd.DataFrame(selected).sort_values("timestamp").reset_index(drop=True)


def _summarize(selected: pd.DataFrame, fee_bps: float) -> tuple[dict[str, Any], pd.DataFrame]:
    trades = selected[["timestamp", "symbol", "entry_price", "realized_label_net_bps"]].copy()
    trades = trades.rename(columns={"timestamp": "decision_timestamp"})
    trades["net_bps"] = trades["realized_label_net_bps"] + 20.0 - fee_bps
    trades["is_win"] = trades["net_bps"] > 0.0
    cash = 100.0
    peak = 100.0
    max_drawdown = 0.0
    cash_path: list[float] = []
    for net in trades["net_bps"]:
        cash *= 1.0 + float(net) / 10_000.0
        peak = max(peak, cash)
        max_drawdown = min(max_drawdown, (cash / peak - 1.0) * 10_000.0)
        cash_path.append(cash)
    trades["cash_after"] = cash_path
    wins = int(trades["is_win"].sum())
    result = {"starting_cash": 100.0, "ending_cash": cash, "return_bps": (cash - 100.0) * 100.0, "fills": len(trades), "trade_days": trades["decision_timestamp"].dt.floor("D").nunique(), "wins": wins, "losses": len(trades) - wins, "win_rate": wins / len(trades) if len(trades) else 0.0, "avg_net_bps": float(trades["net_bps"].mean()) if len(trades) else 0.0, "max_drawdown_bps": max_drawdown, "symbol_counts": trades["symbol"].value_counts().to_dict()}
    return result, trades


def _monthly(trades: pd.DataFrame) -> list[dict[str, Any]]:
    if trades.empty:
        return []
    rows: list[dict[str, Any]] = []
    months = trades["decision_timestamp"].dt.strftime("%Y-%m")
    for month, group in trades.groupby(months, sort=True):
        cash = 100.0
        for net in group["net_bps"]:
            cash *= 1.0 + float(net) / 10_000.0
        rows.append({"month": month, "return_bps": (cash - 100.0) * 100.0, "fills": len(group), "wins": int(group["is_win"].sum()), "losses": int((~group["is_win"]).sum()), "avg_net_bps": float(group["net_bps"].mean())})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only mandatory online selector campaign.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-mandatory-online-selector-20260709"))
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    args = parser.parse_args()
    symbols = [symbol.upper() for symbol in args.symbols]
    train_start = pd.Timestamp("2025-03-01", tz="UTC")
    validation_start = pd.Timestamp("2026-01-01", tz="UTC")
    holdout_start = pd.Timestamp("2026-04-01", tz="UTC")
    latest_end = pd.Timestamp("2026-07-01", tz="UTC")
    raw = _load_data(symbols, train_start - pd.Timedelta(minutes=1), latest_end, args.cache_dir)
    summaries: list[dict[str, Any]] = []
    selected_candidate: dict[str, Any] | None = None
    for hour in HOURS:
        for exit_spec in EXITS:
            config = RetrainConfig(horizon_minutes=exit_spec.horizon_minutes, target_gross_bps=exit_spec.target_gross_bps, stop_loss_gross_bps=exit_spec.stop_loss_gross_bps)
            outcomes = pd.concat([_label_fixed_rows(group, config, hour) for _, group in raw.groupby("symbol")], ignore_index=True)
            outcomes = outcomes[outcomes["label_valid"]].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
            for method, parameter in SELECTORS:
                validation_selected = _select(outcomes, validation_start, holdout_start, method, parameter)
                validation_result, _ = _summarize(validation_selected, 31.0)
                holdout_selected = _select(outcomes, holdout_start, latest_end, method, parameter)
                holdout_costs: dict[str, Any] = {}
                holdout_trades: dict[str, pd.DataFrame] = {}
                for fee in (20.0, 31.0, 51.0):
                    holdout_costs[str(fee)], holdout_trades[str(fee)] = _summarize(holdout_selected, fee)
                item = {"hour_utc": hour, "exit": exit_spec.name, "selector": method, "parameter": parameter, "validation_31bps": validation_result, "holdout_fee_stress": holdout_costs}
                summaries.append(item)
                key = (validation_result["return_bps"], validation_result["avg_net_bps"], validation_result["fills"])
                if selected_candidate is None or key > selected_candidate["key"]:
                    selected_candidate = {"key": key, "hour": hour, "exit": exit_spec.name, "config": asdict(config), "method": method, "parameter": parameter, "costs": holdout_costs, "trades": holdout_trades}
    if selected_candidate is None:
        raise RuntimeError("no online selector candidate completed")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for fee, trades in selected_candidate["trades"].items():
        trades.to_csv(args.out / f"holdout_trades_{int(float(fee))}bps.csv", index=False)
    summary = {"strategy": "all4one_1m_mandatory_online_selector", "status": "RESEARCH_ONLY_MANDATORY_ACTION", "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY", "operational_action": "NO_TRADE", "trade_authorized": False, "selected_by": "best January-March validation return at 31 bps", "selected_hour_utc": selected_candidate["hour"], "selected_exit": selected_candidate["exit"], "selected_config": selected_candidate["config"], "selected_selector": selected_candidate["method"], "selected_parameter": selected_candidate["parameter"], "selected_validation_score": selected_candidate["key"], "selected_holdout_fee_stress": selected_candidate["costs"], "selected_holdout_monthly_31bps": _monthly(selected_candidate["trades"]["31.0"]), "candidate_count": len(summaries), "split": {"warmup_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "limitations": ["Three-symbol local 1m archive universe.", "Every candidate executes once per UTC day; no abstention is available.", "Online selectors use only prior completed outcomes, but counterfactual symbol outcomes assume perfect OHLCV observation.", "OHLCV touch fills omit spread, latency, slippage, queue priority, and partial fills.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

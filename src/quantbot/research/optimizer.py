from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

import pandas as pd

from quantbot.adapters.binance_public.klines import BinancePublicKlineClient, kline_rows_to_events
from quantbot.adapters.binance_public.universe_scan import (
    BinancePublicResearchClient,
    current_top_usdt_symbols,
    pre_screen_asset,
)
from quantbot.data.features import events_to_frame


@dataclass(frozen=True)
class OptimizerCandidate:
    name: str
    momentum_threshold_bps: float
    exit_momentum_bps: float
    max_relative_spread_bps: float
    max_volatility_bps: float
    min_dollar_volume: float
    order_notional: float


@dataclass(frozen=True)
class WindowResult:
    candidate: str
    symbol: str
    window_index: int
    start: str
    end: str
    total_return_bps: float
    max_drawdown_bps: float
    trades: int
    wins: int
    turnover_quote: float
    exposure_fraction: float


DEFAULT_CANDIDATES = [
    OptimizerCandidate("tight_breakout", 10.0, -25.0, 35.0, 350.0, 1000.0, 25.0),
    OptimizerCandidate("balanced_breakout", 6.0, -50.0, 45.0, 450.0, 500.0, 25.0),
    OptimizerCandidate("loose_breakout", 3.0, -75.0, 60.0, 600.0, 250.0, 25.0),
    OptimizerCandidate("hold_winner", 1.0, -100.0, 80.0, 800.0, 100.0, 50.0),
    OptimizerCandidate("small_hold_winner", 1.0, -100.0, 80.0, 800.0, 100.0, 10.0),
    OptimizerCandidate("fast_momentum", 15.0, -50.0, 45.0, 500.0, 500.0, 25.0),
]


def top_public_usdt_symbols(
    top: int = 100,
    halal_candidates_only: bool = True,
    client: BinancePublicResearchClient | None = None,
) -> list[str]:
    rows = current_top_usdt_symbols(client or BinancePublicResearchClient(), limit=top)
    symbols: list[str] = []
    for row in rows:
        status, _ = pre_screen_asset(row.base_asset)
        if halal_candidates_only and status != "needs_scholar_review":
            continue
        symbols.append(row.symbol)
    return symbols


def _window_frames(frame: pd.DataFrame, window_candles: int, step_candles: int) -> list[pd.DataFrame]:
    if frame.empty:
        return []
    if len(frame) <= window_candles:
        return [frame]
    windows: list[pd.DataFrame] = []
    start = 0
    while start + window_candles <= len(frame):
        windows.append(frame.iloc[start : start + window_candles].copy())
        start += step_candles
    if windows and windows[-1].index[-1] != frame.index[-1]:
        windows.append(frame.iloc[-window_candles:].copy())
    return windows


def _max_drawdown_bps(values: list[float]) -> float:
    if not values:
        return 0.0
    peak = values[0]
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        if peak:
            worst = min(worst, (value / peak - 1.0) * 10000.0)
    return abs(worst)


def simulate_candidate_window(
    frame: pd.DataFrame,
    candidate: OptimizerCandidate,
    *,
    starting_quote: float = 1000.0,
    fee_bps: float = 30.0,
) -> dict[str, float | int]:
    cash = starting_quote
    qty = 0.0
    entry_cost = 0.0
    wins = 0
    trades = 0
    turnover = 0.0
    exposure = 0
    equity_curve: list[float] = []
    for _, row in frame.iterrows():
        price = float(row.get("close", 0.0))
        if price <= 0:
            continue
        momentum = float(row.get("momentum_bps", 0.0))
        spread = float(row.get("relative_spread_bps", 9999.0))
        vol = float(row.get("realized_vol_bps", 9999.0))
        dollar_volume = float(row.get("dollar_volume", 0.0))
        can_enter = (
            qty <= 0
            and momentum >= candidate.momentum_threshold_bps
            and spread <= candidate.max_relative_spread_bps
            and vol <= candidate.max_volatility_bps
            and dollar_volume >= candidate.min_dollar_volume
        )
        should_exit = qty > 0 and momentum <= candidate.exit_momentum_bps
        if can_enter:
            notional = min(candidate.order_notional, cash)
            cost = notional * fee_bps / 10000.0
            if notional > cost:
                qty = (notional - cost) / price
                cash -= notional
                entry_cost = notional
                turnover += notional
        elif should_exit:
            gross = qty * price
            cost = gross * fee_bps / 10000.0
            proceeds = gross - cost
            cash += proceeds
            turnover += gross
            trades += 1
            if proceeds > entry_cost:
                wins += 1
            qty = 0.0
            entry_cost = 0.0
        if qty > 0:
            exposure += 1
        equity_curve.append(cash + qty * price)
    if qty > 0 and not frame.empty:
        price = float(frame["close"].iloc[-1])
        gross = qty * price
        cost = gross * fee_bps / 10000.0
        proceeds = gross - cost
        cash += proceeds
        turnover += gross
        trades += 1
        if proceeds > entry_cost:
            wins += 1
        equity_curve.append(cash)
    end_equity = cash
    return_bps = (end_equity / starting_quote - 1.0) * 10000.0
    return {
        "total_return_bps": return_bps,
        "max_drawdown_bps": _max_drawdown_bps(equity_curve),
        "trades": trades,
        "wins": wins,
        "turnover_quote": turnover,
        "exposure_fraction": exposure / max(len(frame), 1),
    }


def _frame_for_symbol(
    symbol: str,
    *,
    interval: str,
    lookback_days: float,
    limit: int,
    client: BinancePublicKlineClient,
) -> pd.DataFrame:
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=lookback_days)
    rows = client.klines_between(
        symbol=symbol,
        interval=interval,
        start_time_ms=int(start.timestamp() * 1000),
        end_time_ms=int(end.timestamp() * 1000),
        max_rows=limit,
    )
    events = kline_rows_to_events(symbol, rows)
    return events_to_frame(events)


def optimize_public_universe(
    *,
    top: int = 100,
    symbols: list[str] | None = None,
    out_dir: str | Path = Path("labs/results/optimizer_public_top100"),
    interval: str = "1m",
    lookback_days: float = 2.0,
    limit_per_symbol: int = 2880,
    window_candles: int = 720,
    step_candles: int = 360,
    fee_bps: float = 30.0,
    halal_candidates_only: bool = True,
    request_pause_seconds: float = 0.05,
    kline_client: BinancePublicKlineClient | None = None,
    universe_client: BinancePublicResearchClient | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected_symbols = symbols or top_public_usdt_symbols(
        top=top,
        halal_candidates_only=halal_candidates_only,
        client=universe_client,
    )
    kline = kline_client or BinancePublicKlineClient()
    window_records: list[dict[str, Any]] = []
    symbol_errors: dict[str, str] = {}
    for symbol in selected_symbols:
        try:
            frame = _frame_for_symbol(
                symbol,
                interval=interval,
                lookback_days=lookback_days,
                limit=limit_per_symbol,
                client=kline,
            )
        except Exception as exc:
            symbol_errors[symbol] = str(exc)
            continue
        for window_index, window in enumerate(_window_frames(frame, window_candles, step_candles), start=1):
            for candidate in DEFAULT_CANDIDATES:
                metrics = simulate_candidate_window(window, candidate, fee_bps=fee_bps)
                window_records.append(
                    asdict(
                        WindowResult(
                            candidate=candidate.name,
                            symbol=symbol,
                            window_index=window_index,
                            start=str(window["timestamp"].iloc[0]) if not window.empty else "",
                            end=str(window["timestamp"].iloc[-1]) if not window.empty else "",
                            total_return_bps=float(metrics["total_return_bps"]),
                            max_drawdown_bps=float(metrics["max_drawdown_bps"]),
                            trades=int(metrics["trades"]),
                            wins=int(metrics["wins"]),
                            turnover_quote=float(metrics["turnover_quote"]),
                            exposure_fraction=float(metrics["exposure_fraction"]),
                        )
                    )
                )
        if request_pause_seconds > 0:
            time.sleep(request_pause_seconds)
    if not window_records:
        raise ValueError("optimizer produced no window results")
    windows = pd.DataFrame(window_records)
    aggregates: list[dict[str, Any]] = []
    for candidate, group in windows.groupby("candidate"):
        returns = group["total_return_bps"].astype(float).tolist()
        trades = group["trades"].astype(int).tolist()
        drawdowns = group["max_drawdown_bps"].astype(float).tolist()
        active_windows = sum(1 for value in trades if value > 0)
        negative_windows = sum(1 for value in returns if value < 0)
        score = (
            median(returns)
            + 0.25 * mean(returns)
            - 0.50 * max(drawdowns)
            - 2.0 * (negative_windows / max(len(returns), 1)) * 100.0
        )
        aggregates.append(
            {
                "candidate": candidate,
                "robust_score": score,
                "mean_return_bps": mean(returns),
                "median_return_bps": median(returns),
                "min_return_bps": min(returns),
                "max_return_bps": max(returns),
                "max_drawdown_bps": max(drawdowns),
                "windows": len(returns),
                "active_windows": active_windows,
                "negative_windows": negative_windows,
                "total_trades": int(sum(trades)),
                "win_rate": (
                    float(group["wins"].sum()) / float(group["trades"].sum())
                    if float(group["trades"].sum()) > 0
                    else 0.0
                ),
                "avg_turnover_quote": float(group["turnover_quote"].mean()),
                "avg_exposure_fraction": float(group["exposure_fraction"].mean()),
            }
        )
    agg = pd.DataFrame(aggregates).sort_values(
        ["robust_score", "median_return_bps", "active_windows"],
        ascending=[False, False, False],
    )
    windows_path = out / "optimizer_windows.csv"
    agg_path = out / "optimizer_candidates.csv"
    model_path = out / "optimizer_model.json"
    summary_path = out / "summary.json"
    windows.to_csv(windows_path, index=False)
    agg.to_csv(agg_path, index=False)
    best_name = str(agg.iloc[0]["candidate"])
    best_params = next(candidate for candidate in DEFAULT_CANDIDATES if candidate.name == best_name)
    model = {
        "model_type": "parameter_grid_optimizer_v1",
        "best_candidate": best_name,
        "best_params": asdict(best_params),
        "top": top,
        "symbols": selected_symbols,
        "symbols_evaluated": sorted(windows["symbol"].unique().tolist()),
        "symbol_errors": symbol_errors,
        "interval": interval,
        "lookback_days": lookback_days,
        "window_candles": window_candles,
        "step_candles": step_candles,
        "fee_bps": fee_bps,
        "note": "Exploratory optimizer output only; walk-forward robustness still required before any paper promotion.",
    }
    model_path.write_text(json.dumps(model, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "best_candidate": best_name,
        "best": agg.iloc[0].to_dict(),
        "candidate_count": len(agg),
        "window_count": len(windows),
        "symbol_count": len(selected_symbols),
        "evaluated_symbol_count": int(windows["symbol"].nunique()),
        "optimizer_candidates_csv": str(agg_path),
        "optimizer_windows_csv": str(windows_path),
        "optimizer_model_json": str(model_path),
        "note": "Research optimizer only; not a live-trading model.",
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return summary

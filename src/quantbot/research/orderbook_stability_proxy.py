from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProxyBacktestConfig:
    starting_cash: float = 100.0
    buy_offset_bps: float = 20.0
    take_profit_bps: float = 40.0
    stable_phase_range_bps: float = 50.0
    horizon_hours: int = 4
    pending_minutes: int = 60
    history_samples: int = 120
    min_history_samples: int = 8
    max_volatility_bps: float = 35.0
    fee_bps_per_side: float = 10.0
    min_stability_probability: float = 0.65
    min_exit_probability: float = 0.60
    min_pair_score: float = 0.55


def shadow_scores(frame: pd.DataFrame, config: ProxyBacktestConfig) -> pd.DataFrame:
    """Reproduce the shadow model with unavailable book inputs set optimistically."""
    close = frame["close"].astype(float)
    returns = close.pct_change()
    volatility_bps = (
        returns.rolling(config.history_samples, min_periods=config.min_history_samples).std(ddof=0)
        * 10_000.0
    )
    observed_range_bps = (
        (close.rolling(config.history_samples, min_periods=config.min_history_samples).max()
         - close.rolling(config.history_samples, min_periods=config.min_history_samples).min())
        / close
        * 10_000.0
    )
    volatility_quality = (1.0 - volatility_bps / config.max_volatility_bps).clip(0.0, 1.0)
    expected_range_bps = np.maximum(
        observed_range_bps,
        config.stable_phase_range_bps * (0.75 + 0.50 * volatility_quality),
    )

    # Perfect spread, balanced depth, full depth quality and complete warmup are
    # intentionally optimistic because historical L2 is unavailable.
    stability = 0.76 + 0.24 * volatility_quality
    range_quality = (expected_range_bps / config.stable_phase_range_bps).clip(0.0, 1.0)
    exit_probability = 0.50 + 0.25 * stability + 0.25 * range_quality
    pair_score = 0.45 + 0.35 * stability + 0.20 * exit_probability
    score = pair_score * stability * exit_probability * range_quality
    eligible = (
        (stability >= config.min_stability_probability)
        & (exit_probability >= config.min_exit_probability)
        & (pair_score >= config.min_pair_score)
        & (expected_range_bps >= config.stable_phase_range_bps)
    )
    return pd.DataFrame(
        {
            "score": score,
            "stability_probability": stability,
            "exit_probability": exit_probability,
            "pair_score": pair_score,
            "expected_range_bps": expected_range_bps,
            "eligible": eligible.fillna(False),
        },
        index=frame.index,
    )


def _max_drawdown_bps(equity: list[float]) -> float:
    if not equity:
        return 0.0
    values = np.asarray(equity, dtype=float)
    peaks = np.maximum.accumulate(values)
    drawdowns = np.divide(values, peaks, out=np.ones_like(values), where=peaks > 0) - 1.0
    return float(-drawdowns.min() * 10_000.0)


def run_proxy_backtest(
    frames: dict[str, pd.DataFrame],
    *,
    decision_start: pd.Timestamp,
    decision_end: pd.Timestamp,
    entry_cutoff: pd.Timestamp | None = None,
    config: ProxyBacktestConfig,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run an optimistic one-minute OHLC proxy for the order-book state machine.

    Decisions use each completed minute's close. Orders cannot fill until the
    next minute. A buy fills at its limit when the minute low touches it, and a
    target fills when a later minute high touches it. These are upper-bound
    assumptions, not evidence of queue-aware passive execution.
    """
    prepared: dict[str, pd.DataFrame] = {}
    for symbol, raw in frames.items():
        frame = raw.sort_index().loc[~raw.index.duplicated(keep="last")].copy()
        if frame.empty:
            continue
        prepared[symbol] = frame.join(shadow_scores(frame, config))
    if not prepared:
        raise ValueError("no usable symbol frames")

    timeline = pd.DatetimeIndex(sorted(set().union(*(frame.index for frame in prepared.values()))))
    timeline = timeline[(timeline >= decision_start) & (timeline < decision_end)]
    entry_cutoff = entry_cutoff or decision_end
    fee = config.fee_bps_per_side / 10_000.0
    cash = config.starting_cash
    pending: dict[str, Any] | None = None
    position: dict[str, Any] | None = None
    attempts: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []

    for timestamp in timeline:
        if pending is not None:
            frame = prepared[pending["symbol"]]
            if timestamp >= pending["expires_at"]:
                pending["status"] = "expired"
                pending["resolved_at"] = timestamp
                attempts.append(pending)
                pending = None
            elif timestamp > pending["created_at"] and timestamp in frame.index:
                row = frame.loc[timestamp]
                if float(row["low"]) <= pending["limit_price"]:
                    entry_cost = cash
                    quantity = cash / (pending["limit_price"] * (1.0 + fee))
                    position = {
                        "symbol": pending["symbol"],
                        "entry_time": timestamp,
                        "entry_price": pending["limit_price"],
                        "quantity": quantity,
                        "entry_cost": entry_cost,
                        "target_price": pending["limit_price"]
                        * (1.0 + config.take_profit_bps / 10_000.0),
                        "timeout_at": timestamp + timedelta(hours=config.horizon_hours),
                    }
                    pending["status"] = "filled"
                    pending["resolved_at"] = timestamp
                    attempts.append(pending)
                    pending = None
                    cash = 0.0
        elif position is not None:
            frame = prepared[position["symbol"]]
            if timestamp in frame.index:
                row = frame.loc[timestamp]
                exit_price: float | None = None
                reason: str | None = None
                if timestamp > position["entry_time"] and float(row["high"]) >= position["target_price"]:
                    exit_price = position["target_price"]
                    reason = "target_40bps"
                elif timestamp >= position["timeout_at"]:
                    exit_price = float(row["close"])
                    reason = "four_hour_timeout_close"
                if exit_price is not None:
                    proceeds = position["quantity"] * exit_price * (1.0 - fee)
                    net_return_bps = (proceeds / position["entry_cost"] - 1.0) * 10_000.0
                    gross_return_bps = (exit_price / position["entry_price"] - 1.0) * 10_000.0
                    trades.append(
                        {
                            **position,
                            "exit_time": timestamp,
                            "exit_price": exit_price,
                            "exit_reason": reason,
                            "gross_return_bps": gross_return_bps,
                            "net_return_bps": net_return_bps,
                            "pnl_quote": proceeds - position["entry_cost"],
                        }
                    )
                    cash = proceeds
                    position = None
        elif timestamp < entry_cutoff:
            candidates: list[tuple[float, str, pd.Series]] = []
            for symbol, frame in prepared.items():
                if timestamp not in frame.index:
                    continue
                row = frame.loc[timestamp]
                if bool(row["eligible"]):
                    candidates.append((float(row["score"]), symbol, row))
            if candidates:
                score, symbol, row = max(candidates, key=lambda item: (item[0], item[1]))
                stable_price = float(row["close"])
                pending = {
                    "symbol": symbol,
                    "created_at": timestamp,
                    "expires_at": timestamp + timedelta(minutes=config.pending_minutes),
                    "stable_price": stable_price,
                    "limit_price": stable_price * (1.0 - config.buy_offset_bps / 10_000.0),
                    "selection_score": score,
                    "stability_probability": float(row["stability_probability"]),
                    "exit_probability": float(row["exit_probability"]),
                    "expected_range_bps": float(row["expected_range_bps"]),
                }

        marked_equity = cash
        if position is not None:
            frame = prepared[position["symbol"]]
            if timestamp in frame.index:
                marked_equity = position["quantity"] * float(frame.loc[timestamp, "close"]) * (1.0 - fee)
            else:
                marked_equity = position["entry_cost"]
        equity_rows.append({"timestamp": timestamp, "equity": marked_equity})

    if pending is not None:
        pending["status"] = "censored_at_end"
        pending["resolved_at"] = decision_end
        attempts.append(pending)

    trades_frame = pd.DataFrame(trades)
    attempts_frame = pd.DataFrame(attempts)
    equity_frame = pd.DataFrame(equity_rows)
    target_count = int((trades_frame.get("exit_reason", pd.Series(dtype=str)) == "target_40bps").sum())
    timeout_count = int((trades_frame.get("exit_reason", pd.Series(dtype=str)) == "four_hour_timeout_close").sum())
    filled_attempts = int((attempts_frame.get("status", pd.Series(dtype=str)) == "filled").sum())
    expired_attempts = int((attempts_frame.get("status", pd.Series(dtype=str)) == "expired").sum())
    final_equity = float(equity_frame.iloc[-1]["equity"]) if not equity_frame.empty else cash
    net_returns = trades_frame.get("net_return_bps", pd.Series(dtype=float))
    summary: dict[str, Any] = {
        "fidelity": "OHLC_1M_OPTIMISTIC_UPPER_BOUND",
        "decision_start": decision_start.isoformat(),
        "decision_end": decision_end.isoformat(),
        "entry_cutoff": entry_cutoff.isoformat(),
        "symbols": sorted(prepared),
        "starting_cash": config.starting_cash,
        "ending_equity": final_equity,
        "total_return_bps": (final_equity / config.starting_cash - 1.0) * 10_000.0,
        "max_drawdown_bps": _max_drawdown_bps(equity_frame.get("equity", pd.Series(dtype=float)).tolist()),
        "submitted_buys": len(attempts_frame),
        "filled_buys": filled_attempts,
        "expired_buys": expired_attempts,
        "fill_rate": filled_attempts / len(attempts_frame) if len(attempts_frame) else 0.0,
        "closed_trades": len(trades_frame),
        "target_exits": target_count,
        "timeout_exits": timeout_count,
        "open_position_at_end": position is not None,
        "target_rate": target_count / len(trades_frame) if len(trades_frame) else 0.0,
        "average_net_bps_per_trade": float(net_returns.mean()) if not net_returns.empty else 0.0,
        "median_net_bps_per_trade": float(net_returns.median()) if not net_returns.empty else 0.0,
        "fee_bps_per_side": config.fee_bps_per_side,
        "warning": (
            "One-minute OHLC proxy with perfect spread/depth, touch fills, no queue, no partial fills, "
            "no slippage, and no trained DL model. It can reject but cannot validate the L2 strategy."
        ),
    }
    return summary, trades_frame, attempts_frame, equity_frame

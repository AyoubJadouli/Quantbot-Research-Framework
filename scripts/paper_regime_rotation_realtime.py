#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

from quantbot.adapters.binance_public.klines import BinancePublicKlineClient
from quantbot.research import robust_regime_rotation as rotation_core


@dataclass(frozen=True)
class RuntimeConfig:
    rest_base: str
    refresh_seconds: float
    history_limit: int
    starting_cash_usdt: float
    round_trip_cost_bps: float
    state_path: Path
    events_path: Path
    pause_file: Path
    late_rebalance_allow: bool
    late_rebalance_max_days: int
    symbols: tuple[str, ...]
    spec: rotation_core.GuardedRotationSpec


@dataclass(frozen=True)
class LiveDecision:
    decision_month: str
    signal_time: pd.Timestamp
    execution_time: pd.Timestamp
    max_input_time: pd.Timestamp
    calibration_start: pd.Timestamp
    calibration_last_known_time: pd.Timestamp
    chosen_formation_days: int
    chosen_top_k: int
    chosen_market_threshold_bps: float
    chosen_min_selected_formation_bps: float
    chosen_metrics: dict[str, float | str]
    target_weights: dict[str, float]
    selected_symbols: list[str]
    target_exposure: float
    maximum_pair_weight: float
    status: str


@dataclass
class PaperState:
    version: int
    config_hash: str
    started_at: str
    updated_at: str
    status: str
    cash_usdt: float
    holdings: dict[str, float] = field(default_factory=dict)
    processed_months: list[str] = field(default_factory=list)
    last_error: str | None = None
    last_tick_at: str | None = None
    last_observed_candle_time: str | None = None
    last_decision: dict[str, Any] | None = None
    last_equity_usdt: float | None = None
    realized_fee_usdt: float = 0.0
    rebalance_count: int = 0


def _load_config(path: Path) -> RuntimeConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if raw.get("trade_authorized") is not False:
        raise ValueError("paper realtime config must set trade_authorized: false")
    if raw.get("paper_only") is not True:
        raise ValueError("paper realtime config must set paper_only: true")
    rotation = raw.get("rotation") or {}
    late = raw.get("late_rebalance") or {}
    spec = rotation_core.GuardedRotationSpec(
        formation_days_values=tuple(int(v) for v in rotation["formation_days_values"]),
        top_k_values=tuple(int(v) for v in rotation["top_k_values"]),
        market_threshold_bps_values=tuple(float(v) for v in rotation["market_threshold_bps_values"]),
        min_selected_formation_bps_values=tuple(
            float(v) for v in rotation["min_selected_formation_bps_values"]
        ),
        calibration_windows=int(rotation["calibration_windows"]),
        required_history_days=int(rotation.get("required_history_days", 365)),
        min_calibration_trades=int(rotation.get("min_calibration_trades", 3)),
        selection_round_trip_cost_bps=float(
            rotation.get("selection_round_trip_cost_bps", 20.0)
        ),
        max_drawdown_weight=float(rotation.get("max_drawdown_weight", 0.2)),
        loss_penalty_bps=float(rotation.get("loss_penalty_bps", 150.0)),
        low_trade_penalty_bps=float(rotation.get("low_trade_penalty_bps", 250.0)),
        concentration_limit=float(rotation.get("concentration_limit", 0.45)),
        concentration_penalty_bps=float(rotation.get("concentration_penalty_bps", 1500.0)),
    )
    symbols = tuple(str(symbol).upper() for symbol in raw["symbols"])
    if not symbols or len(symbols) != len(set(symbols)):
        raise ValueError("symbols must be nonempty and unique")
    if int(raw.get("history_limit", 1000)) > 1000:
        raise ValueError("Binance public kline limit cannot exceed 1000")
    return RuntimeConfig(
        rest_base=str(raw.get("rest_base", "https://data-api.binance.vision")),
        refresh_seconds=float(raw.get("refresh_seconds", 3600.0)),
        history_limit=int(raw.get("history_limit", 1000)),
        starting_cash_usdt=float(raw.get("starting_cash_usdt", 100.0)),
        round_trip_cost_bps=float(raw.get("round_trip_cost_bps", 31.0)),
        state_path=Path(raw.get("state_path", "data/runtime/regime-rotation-paper-state.json")),
        events_path=Path(raw.get("events_path", "labs/results/regime-rotation-paper-realtime/events.jsonl")),
        pause_file=Path(raw.get("pause_file", "data/runtime/regime-rotation-paper.pause")),
        late_rebalance_allow=bool(late.get("allow", True)),
        late_rebalance_max_days=int(late.get("max_late_days", 7)),
        symbols=symbols,
        spec=spec,
    )


def _config_hash(cfg: RuntimeConfig) -> str:
    payload = {
        "symbols": cfg.symbols,
        "round_trip_cost_bps": cfg.round_trip_cost_bps,
        "late_rebalance_allow": cfg.late_rebalance_allow,
        "late_rebalance_max_days": cfg.late_rebalance_max_days,
        "spec": asdict(cfg.spec),
    }
    return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _new_state(cfg: RuntimeConfig, *, config_hash: str) -> PaperState:
    now = datetime.now(timezone.utc).isoformat()
    return PaperState(
        version=1,
        config_hash=config_hash,
        started_at=now,
        updated_at=now,
        status="initialized",
        cash_usdt=cfg.starting_cash_usdt,
    )


def _state_from_payload(payload: dict[str, Any]) -> PaperState:
    return PaperState(
        version=int(payload.get("version", 1)),
        config_hash=str(payload["config_hash"]),
        started_at=str(payload["started_at"]),
        updated_at=str(payload["updated_at"]),
        status=str(payload.get("status", "loaded")),
        cash_usdt=float(payload["cash_usdt"]),
        holdings={str(k): float(v) for k, v in (payload.get("holdings") or {}).items()},
        processed_months=[str(v) for v in payload.get("processed_months", [])],
        last_error=payload.get("last_error"),
        last_tick_at=payload.get("last_tick_at"),
        last_observed_candle_time=payload.get("last_observed_candle_time"),
        last_decision=payload.get("last_decision"),
        last_equity_usdt=(
            None if payload.get("last_equity_usdt") is None else float(payload["last_equity_usdt"])
        ),
        realized_fee_usdt=float(payload.get("realized_fee_usdt", 0.0)),
        rebalance_count=int(payload.get("rebalance_count", 0)),
    )


def _load_state(cfg: RuntimeConfig, *, reset: bool = False) -> PaperState:
    config_hash = _config_hash(cfg)
    if reset or not cfg.state_path.exists():
        return _new_state(cfg, config_hash=config_hash)
    state = _state_from_payload(json.loads(cfg.state_path.read_text(encoding="utf-8")))
    if state.config_hash != config_hash:
        raise ValueError(
            "existing paper state was created with a different strategy config; "
            "use --reset-state to intentionally start a new paper run"
        )
    return state


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def _save_state(cfg: RuntimeConfig, state: PaperState) -> None:
    state.updated_at = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(cfg.state_path, asdict(state))


def _append_event(cfg: RuntimeConfig, event: dict[str, Any]) -> None:
    cfg.events_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True, default=str) + "\n")


def _rows_to_frame(rows: list[list[Any]], *, now_ms: int, closed_only: bool) -> pd.DataFrame:
    frame = pd.DataFrame(
        rows,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trade_count",
            "taker_buy_base_volume",
            "taker_buy_quote_volume",
            "ignore",
        ],
    )
    if frame.empty:
        return frame
    frame = frame[frame["open_time"].astype("int64") <= now_ms].copy()
    if closed_only:
        frame = frame[frame["close_time"].astype("int64") <= now_ms].copy()
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True)
    for column in ("open", "high", "low", "close", "quote_volume"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    return frame[["timestamp", "open", "high", "low", "close", "quote_volume"]]


def _fetch_daily_frames(
    client: BinancePublicKlineClient,
    cfg: RuntimeConfig,
    *,
    now: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    now_ms = int(now.timestamp() * 1000)
    closed: dict[str, pd.DataFrame] = {}
    observed: dict[str, pd.DataFrame] = {}
    for symbol in cfg.symbols:
        rows = client.klines(symbol=symbol, interval="1d", limit=cfg.history_limit)
        closed_frame = _rows_to_frame(rows, now_ms=now_ms, closed_only=True)
        observed_frame = _rows_to_frame(rows, now_ms=now_ms, closed_only=False)
        if closed_frame.empty or observed_frame.empty:
            raise RuntimeError(f"{symbol} returned no usable public daily candles")
        closed[symbol] = closed_frame
        observed[symbol] = observed_frame
    return closed, observed


def _shared_closed_index(frames: dict[str, pd.DataFrame], symbols: tuple[str, ...]) -> pd.DatetimeIndex:
    shared: pd.DatetimeIndex | None = None
    for symbol in symbols:
        index = pd.DatetimeIndex(pd.to_datetime(frames[symbol]["timestamp"], utc=True))
        if shared is None:
            shared = index
        else:
            shared = shared.intersection(index)
    if shared is None or len(shared) < 2:
        raise ValueError("public data did not produce a shared closed daily index")
    shared = pd.DatetimeIndex(sorted(shared), tz="UTC")
    gaps = shared[1:] - shared[:-1]
    if bool((gaps != pd.Timedelta(days=1)).any()):
        raise ValueError("shared closed daily candles are not contiguous")
    return shared


def _aligned_matrix(
    frames: dict[str, pd.DataFrame],
    symbols: tuple[str, ...],
    index: pd.DatetimeIndex,
    column: str,
) -> np.ndarray:
    values = []
    for symbol in symbols:
        frame = frames[symbol].set_index("timestamp").loc[index]
        values.append(pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=np.float64))
    return np.column_stack(values)


def _month_open(value: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(year=value.year, month=value.month, day=1, tz="UTC")


def _add_month(value: pd.Timestamp) -> pd.Timestamp:
    month = 1 if value.month == 12 else value.month + 1
    year = value.year + 1 if value.month == 12 else value.year
    return pd.Timestamp(year=year, month=month, day=1, tz="UTC")


def _timestamp_location(index: pd.DatetimeIndex, value: pd.Timestamp) -> int:
    matches = np.flatnonzero(index == value)
    if len(matches) != 1:
        raise ValueError(f"timestamp missing from closed daily grid: {value}")
    return int(matches[0])


def _snapshot_for_month(
    *,
    month_open: pd.Timestamp,
    index: pd.DatetimeIndex,
    open_matrix: np.ndarray,
    close_matrix: np.ndarray,
    spec: rotation_core.GuardedRotationSpec,
    known_return: bool,
) -> rotation_core._MonthlySnapshot:
    signal_time = month_open - pd.Timedelta(days=1)
    signal_index = _timestamp_location(index, signal_time)
    maximum_horizon = max(spec.formation_days_values)
    if signal_index < maximum_horizon:
        raise ValueError("insufficient formation history")
    eligible = np.full(len(open_matrix.T), signal_index + 1 >= spec.required_history_days, dtype=np.bool_)
    returns_by_horizon: dict[int, np.ndarray] = {}
    for formation_days in spec.formation_days_values:
        start_index = signal_index - formation_days
        values = close_matrix[signal_index] / close_matrix[start_index] - 1.0
        if not bool(np.isfinite(values).all()):
            raise ValueError("formation returns contain nonfinite values")
        returns_by_horizon[formation_days] = values.astype(np.float64, copy=True)
    if known_return:
        execution_index = _timestamp_location(index, month_open)
        known_hold_returns = close_matrix[signal_index] / open_matrix[execution_index] - 1.0
    else:
        execution_index = signal_index + 1
        known_hold_returns = np.zeros(len(open_matrix.T), dtype=np.float64)
    return rotation_core._MonthlySnapshot(
        execution_index=execution_index,
        signal_index=signal_index,
        next_execution_index=signal_index + 1,
        eligible=eligible,
        returns_by_horizon=returns_by_horizon,
        known_hold_returns=known_hold_returns.astype(np.float64, copy=True),
    )


def _completed_history_months(
    *,
    current_month: pd.Timestamp,
    latest_closed: pd.Timestamp,
) -> list[pd.Timestamp]:
    months: list[pd.Timestamp] = []
    cursor = _month_open(latest_closed)
    while cursor < current_month:
        signal_time = _add_month(cursor) - pd.Timedelta(days=1)
        if signal_time <= latest_closed:
            months.append(cursor)
        cursor = _add_month(cursor)
    earliest = _month_open(latest_closed - pd.Timedelta(days=1200))
    while months and months[0] > earliest:
        break
    return months


def _all_complete_months(index: pd.DatetimeIndex, current_month: pd.Timestamp) -> list[pd.Timestamp]:
    months = []
    for value in index:
        if value.day != 1 or value >= current_month:
            continue
        signal_time = _add_month(value) - pd.Timedelta(days=1)
        if signal_time in index:
            months.append(pd.Timestamp(value))
    return months


def make_live_decision(
    closed_frames: dict[str, pd.DataFrame],
    cfg: RuntimeConfig,
    *,
    now: pd.Timestamp,
) -> LiveDecision:
    now = pd.Timestamp(now).tz_convert("UTC") if pd.Timestamp(now).tzinfo else pd.Timestamp(now).tz_localize("UTC")
    current_month = _month_open(now)
    index = _shared_closed_index(closed_frames, cfg.symbols)
    latest_closed = index[-1]
    signal_time = current_month - pd.Timedelta(days=1)
    if latest_closed < signal_time:
        raise ValueError(f"waiting for closed signal day {signal_time.date()}")

    open_matrix = _aligned_matrix(closed_frames, cfg.symbols, index, "open")
    close_matrix = _aligned_matrix(closed_frames, cfg.symbols, index, "close")
    history_months = _all_complete_months(index, current_month)
    history: list[rotation_core._MonthlySnapshot] = []
    for month in history_months:
        try:
            history.append(
                _snapshot_for_month(
                    month_open=month,
                    index=index,
                    open_matrix=open_matrix,
                    close_matrix=close_matrix,
                    spec=cfg.spec,
                    known_return=True,
                )
            )
        except ValueError:
            continue
    if len(history) < cfg.spec.calibration_windows:
        raise ValueError(
            f"need {cfg.spec.calibration_windows} closed calibration months, got {len(history)}"
        )
    calibration_history = history[-cfg.spec.calibration_windows :]
    current = _snapshot_for_month(
        month_open=current_month,
        index=index,
        open_matrix=open_matrix,
        close_matrix=close_matrix,
        spec=cfg.spec,
        known_return=False,
    )
    params, metrics = rotation_core._select_policy(
        calibration_history,
        rotation_core._policy_grid(cfg.spec),
        cfg.spec,
    )
    if params is None:
        target = np.zeros(len(cfg.symbols), dtype=np.float64)
        chosen = {
            "chosen_formation_days": 0,
            "chosen_top_k": 0,
            "chosen_market_threshold_bps": 0.0,
            "chosen_min_selected_formation_bps": 0.0,
        }
        status = "NO_TRADE"
    else:
        target = rotation_core._candidate_weights(current, params)
        chosen = {
            "chosen_formation_days": params.formation_days,
            "chosen_top_k": params.top_k,
            "chosen_market_threshold_bps": params.market_threshold_bps,
            "chosen_min_selected_formation_bps": params.min_selected_formation_bps,
        }
        status = "TARGET" if float(target.sum()) > 0.0 else "NO_TRADE"
    weights = {
        symbol: float(weight)
        for symbol, weight in zip(cfg.symbols, target, strict=True)
        if float(weight) > 0.0
    }
    return LiveDecision(
        decision_month=current_month.strftime("%Y-%m"),
        signal_time=signal_time,
        execution_time=current_month,
        max_input_time=signal_time,
        calibration_start=current_month - pd.DateOffset(months=cfg.spec.calibration_windows),
        calibration_last_known_time=signal_time,
        chosen_formation_days=int(chosen["chosen_formation_days"]),
        chosen_top_k=int(chosen["chosen_top_k"]),
        chosen_market_threshold_bps=float(chosen["chosen_market_threshold_bps"]),
        chosen_min_selected_formation_bps=float(chosen["chosen_min_selected_formation_bps"]),
        chosen_metrics=dict(metrics),
        target_weights=weights,
        selected_symbols=list(weights),
        target_exposure=float(target.sum()),
        maximum_pair_weight=float(target.max()) if len(target) else 0.0,
        status=status,
    )


def _latest_prices(observed_frames: dict[str, pd.DataFrame], symbols: tuple[str, ...]) -> dict[str, float]:
    prices: dict[str, float] = {}
    for symbol in symbols:
        frame = observed_frames[symbol].sort_values("timestamp")
        prices[symbol] = float(frame.iloc[-1]["close"])
    return prices


def _latest_observed_time(observed_frames: dict[str, pd.DataFrame], symbols: tuple[str, ...]) -> pd.Timestamp:
    return min(pd.Timestamp(observed_frames[symbol]["timestamp"].max()) for symbol in symbols)


def _fill_prices(
    observed_frames: dict[str, pd.DataFrame],
    symbols: tuple[str, ...],
    *,
    execution_time: pd.Timestamp,
    now: pd.Timestamp,
) -> tuple[dict[str, float], str, int]:
    now_day = pd.Timestamp(now).tz_convert("UTC").normalize()
    late_days = max(0, int((now_day - execution_time).days))
    prices: dict[str, float] = {}
    fill_source = "latest_observed_close_after_sleep"
    if late_days == 0:
        fill_source = "month_open_public_kline_open"
    for symbol in symbols:
        frame = observed_frames[symbol].sort_values("timestamp")
        exact = frame[frame["timestamp"] == execution_time]
        if late_days == 0 and not exact.empty:
            prices[symbol] = float(exact.iloc[-1]["open"])
        else:
            prices[symbol] = float(frame.iloc[-1]["close"])
    return prices, fill_source, late_days


def _equity(state: PaperState, prices: dict[str, float]) -> float:
    return state.cash_usdt + sum(float(qty) * prices[symbol] for symbol, qty in state.holdings.items())


def _rebalance(
    state: PaperState,
    cfg: RuntimeConfig,
    decision: LiveDecision,
    prices: dict[str, float],
    *,
    fill_source: str,
    late_days: int,
) -> dict[str, Any]:
    before_equity = _equity(state, prices)
    current_values = {
        symbol: state.holdings.get(symbol, 0.0) * prices[symbol] for symbol in cfg.symbols
    }
    target_weights = {symbol: decision.target_weights.get(symbol, 0.0) for symbol in cfg.symbols}
    turnover = sum(abs(before_equity * target_weights[symbol] - current_values[symbol]) for symbol in cfg.symbols)
    one_way_fee_bps = cfg.round_trip_cost_bps / 2.0
    fee_usdt = turnover * one_way_fee_bps / 10_000.0
    after_fee_equity = max(before_equity - fee_usdt, 0.0)
    state.holdings = {
        symbol: after_fee_equity * target_weights[symbol] / prices[symbol]
        for symbol in cfg.symbols
        if target_weights[symbol] > 0.0
    }
    state.cash_usdt = after_fee_equity * max(0.0, 1.0 - sum(target_weights.values()))
    state.realized_fee_usdt += fee_usdt
    state.processed_months.append(decision.decision_month)
    state.processed_months = sorted(set(state.processed_months))
    state.rebalance_count += 1
    after_equity = _equity(state, prices)
    event = {
        "event_type": "paper_monthly_rebalance",
        "paper_only": True,
        "trade_authorized": False,
        "decision_month": decision.decision_month,
        "signal_time": decision.signal_time.isoformat(),
        "execution_time": decision.execution_time.isoformat(),
        "fill_source": fill_source,
        "late_days": late_days,
        "status": decision.status,
        "selected_symbols": decision.selected_symbols,
        "target_weights": decision.target_weights,
        "prices": prices,
        "turnover_usdt": turnover,
        "fee_usdt": fee_usdt,
        "before_equity_usdt": before_equity,
        "after_equity_usdt": after_equity,
        "cash_usdt": state.cash_usdt,
        "holdings": state.holdings,
        "chosen": {
            "formation_days": decision.chosen_formation_days,
            "top_k": decision.chosen_top_k,
            "market_threshold_bps": decision.chosen_market_threshold_bps,
            "min_selected_formation_bps": decision.chosen_min_selected_formation_bps,
            "metrics": decision.chosen_metrics,
        },
    }
    state.last_decision = {
        key: value
        for key, value in event.items()
        if key not in {"prices", "holdings"}
    }
    state.status = f"rebalanced {decision.decision_month}: {decision.status}"
    return event


def tick(
    *,
    cfg: RuntimeConfig,
    state: PaperState,
    closed_frames: dict[str, pd.DataFrame],
    observed_frames: dict[str, pd.DataFrame],
    now: pd.Timestamp,
    paused: bool,
) -> dict[str, Any]:
    prices = _latest_prices(observed_frames, cfg.symbols)
    state.last_tick_at = datetime.now(timezone.utc).isoformat()
    state.last_observed_candle_time = _latest_observed_time(observed_frames, cfg.symbols).isoformat()
    state.last_equity_usdt = _equity(state, prices)
    if paused:
        state.status = "paused by pause file; no paper rebalance emitted"
        return {"event_type": "paper_tick_paused", "equity_usdt": state.last_equity_usdt}
    decision = make_live_decision(closed_frames, cfg, now=now)
    if decision.decision_month in state.processed_months:
        state.status = f"holding processed month {decision.decision_month}"
        return {
            "event_type": "paper_tick_noop",
            "decision_month": decision.decision_month,
            "equity_usdt": state.last_equity_usdt,
        }
    fill_prices, fill_source, late_days = _fill_prices(
        observed_frames,
        cfg.symbols,
        execution_time=decision.execution_time,
        now=now,
    )
    if late_days > 0 and not cfg.late_rebalance_allow:
        state.status = f"late rebalance skipped for {decision.decision_month}"
        state.processed_months.append(decision.decision_month)
        return {"event_type": "paper_late_rebalance_skipped", "late_days": late_days}
    if late_days > cfg.late_rebalance_max_days:
        state.status = (
            f"late rebalance skipped for {decision.decision_month}; "
            f"{late_days} days exceeds max {cfg.late_rebalance_max_days}"
        )
        state.processed_months.append(decision.decision_month)
        return {"event_type": "paper_late_rebalance_too_late", "late_days": late_days}
    return _rebalance(
        state,
        cfg,
        decision,
        fill_prices,
        fill_source=fill_source,
        late_days=late_days,
    )


def _print_status(state: PaperState, event: dict[str, Any]) -> None:
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    equity = state.last_equity_usdt if state.last_equity_usdt is not None else state.cash_usdt
    holdings = ", ".join(f"{symbol}:{qty:.8g}" for symbol, qty in state.holdings.items()) or "cash"
    print(
        f"[{updated}] {state.status} | equity={equity:.4f} USDT | "
        f"cash={state.cash_usdt:.4f} | holdings={holdings} | event={event.get('event_type')}",
        flush=True,
    )


def _run_summary(cfg: RuntimeConfig, state: PaperState, *, loops: int) -> dict[str, Any]:
    return {
        "mode": "paper_realtime_regime_rotation",
        "paper_only": True,
        "trade_authorized": False,
        "loops": loops,
        "status": state.status,
        "cash_usdt": state.cash_usdt,
        "holdings": state.holdings,
        "last_equity_usdt": state.last_equity_usdt,
        "rebalance_count": state.rebalance_count,
        "processed_months": state.processed_months,
        "last_error": state.last_error,
        "state_path": str(cfg.state_path),
        "events_path": str(cfg.events_path),
        "pause_file": str(cfg.pause_file),
        "config": {
            "symbols": cfg.symbols,
            "refresh_seconds": cfg.refresh_seconds,
            "history_limit": cfg.history_limit,
            "round_trip_cost_bps": cfg.round_trip_cost_bps,
            "late_rebalance_allow": cfg.late_rebalance_allow,
            "late_rebalance_max_days": cfg.late_rebalance_max_days,
        },
    }


def run(
    config_path: Path,
    *,
    iterations: int | None,
    refresh_seconds: float | None,
    reset_state: bool,
    once: bool,
) -> dict[str, Any]:
    cfg = _load_config(config_path)
    if refresh_seconds is not None:
        cfg = replace(cfg, refresh_seconds=refresh_seconds)
    if once:
        iterations = 1
    state = _load_state(cfg, reset=reset_state)
    client = BinancePublicKlineClient(rest_base=cfg.rest_base, timeout_seconds=20.0)
    loop = 0
    try:
        while iterations is None or loop < iterations:
            now = pd.Timestamp.now(tz="UTC")
            try:
                closed, observed = _fetch_daily_frames(client, cfg, now=now)
                event = tick(
                    cfg=cfg,
                    state=state,
                    closed_frames=closed,
                    observed_frames=observed,
                    now=now,
                    paused=cfg.pause_file.exists(),
                )
                state.last_error = None
                _append_event(
                    cfg,
                    {
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                        **event,
                        "status": state.status,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - paper loop should survive outages.
                state.last_error = str(exc)
                state.status = "error; saved state and will retry"
                event = {"event_type": "paper_tick_error", "error": str(exc)}
            _save_state(cfg, state)
            _print_status(state, event)
            loop += 1
            if iterations is not None and loop >= iterations:
                break
            time.sleep(cfg.refresh_seconds)
    except KeyboardInterrupt:
        state.status = "stopped by keyboard interrupt; state saved"
        _save_state(cfg, state)
        _print_status(state, {"event_type": "paper_stopped"})
    return _run_summary(cfg, state, loops=loop)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Realtime public-data paper test for the fine-tuned monthly regime rotation."
    )
    parser.add_argument("--config", type=Path, default=Path("config/regime-rotation-paper-realtime.yaml"))
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--refresh-seconds", type=float, default=None)
    parser.add_argument("--reset-state", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    summary = run(
        args.config,
        iterations=args.iterations,
        refresh_seconds=args.refresh_seconds,
        reset_state=args.reset_state,
        once=args.once,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"state: {summary['state_path']}", flush=True)
    print(f"events: {summary['events_path']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

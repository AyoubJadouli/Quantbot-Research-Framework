#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from simulate_orderbook_stability_live import BookSnapshot, _decimal, _fetch_depth

from quantbot.domain.signals import SignalSide
from quantbot.ml.aegis_flow import AegisFlowCheckpointPredictor
from quantbot.ml.aegis_flow_dataset import BASE_FEATURES
from quantbot.strategy.aegis_flow import AegisFlowConfig, AegisFlowStrategy


@dataclass(frozen=True)
class RuntimeConfig:
    symbols: list[str]
    rest_base: str
    depth_limit: int
    refresh_seconds: float
    history_samples: int
    minimum_history_samples: int
    starting_cash_usdt: Decimal
    pending_entry_minutes: int
    fee_bps_per_side: Decimal
    strategy: AegisFlowConfig


@dataclass
class PendingEntry:
    symbol: str
    created_at: datetime
    expires_at: datetime
    limit_price: Decimal
    confidence: Decimal
    expected_utility_bps: Decimal


@dataclass
class Position:
    symbol: str
    entry_time: datetime
    entry_price: Decimal
    quantity: Decimal
    entry_cost: Decimal
    strategy: AegisFlowStrategy


@dataclass
class PaperState:
    cash_usdt: Decimal
    phase: str = "scan"
    status: str = "starting"
    pending: PendingEntry | None = None
    position: Position | None = None
    closed_trades: list[dict[str, object]] = field(default_factory=list)
    submitted_entries: int = 0
    expired_entries: int = 0


def _clamp(value: Decimal, lower: Decimal = Decimal("0"), upper: Decimal = Decimal("1")) -> Decimal:
    return max(lower, min(upper, value))


def _load_config(path: Path) -> RuntimeConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    strategy_raw = raw.get("strategy", {})
    strategy = AegisFlowConfig(
        entry_offset_bps=_decimal(strategy_raw.get("entry_offset_bps"), Decimal("20")),
        default_take_profit_bps=_decimal(
            strategy_raw.get("default_take_profit_bps"), Decimal("50")
        ),
        default_stop_loss_bps=_decimal(strategy_raw.get("default_stop_loss_bps"), Decimal("30")),
        minimum_take_profit_bps=_decimal(
            strategy_raw.get("minimum_take_profit_bps"), Decimal("30")
        ),
        maximum_take_profit_bps=_decimal(
            strategy_raw.get("maximum_take_profit_bps"), Decimal("100")
        ),
        minimum_stop_loss_bps=_decimal(strategy_raw.get("minimum_stop_loss_bps"), Decimal("20")),
        maximum_stop_loss_bps=_decimal(strategy_raw.get("maximum_stop_loss_bps"), Decimal("55")),
        hard_stop_bps=_decimal(strategy_raw.get("hard_stop_bps"), Decimal("60")),
        estimated_round_trip_cost_bps=_decimal(
            strategy_raw.get("estimated_round_trip_cost_bps"), Decimal("20")
        ),
        minimum_net_edge_bps=_decimal(strategy_raw.get("minimum_net_edge_bps"), Decimal("8")),
        minimum_expected_utility_bps=_decimal(
            strategy_raw.get("minimum_expected_utility_bps"), Decimal("8")
        ),
        minimum_entry_fill_probability=_decimal(
            strategy_raw.get("minimum_entry_fill_probability"), Decimal("0.65")
        ),
        minimum_take_profit_probability=_decimal(
            strategy_raw.get("minimum_take_profit_probability"), Decimal("0.75")
        ),
        maximum_uncertainty=_decimal(strategy_raw.get("maximum_uncertainty"), Decimal("0.12")),
        emergency_stop_probability=_decimal(
            strategy_raw.get("emergency_stop_probability"), Decimal("0.58")
        ),
        maximum_relative_spread_bps=_decimal(
            strategy_raw.get("maximum_relative_spread_bps"), Decimal("12")
        ),
        maximum_depth_imbalance_abs=_decimal(
            strategy_raw.get("maximum_depth_imbalance_abs"), Decimal("0.80")
        ),
        priority_ticks=int(strategy_raw.get("priority_ticks", 1)),
        maximum_priority_concession_bps=_decimal(
            strategy_raw.get("maximum_priority_concession_bps"), Decimal("2")
        ),
        probability_sum_tolerance=_decimal(
            strategy_raw.get("probability_sum_tolerance"), Decimal("0.02")
        ),
        universe_size=int(strategy_raw.get("universe_size", 10)),
    )
    symbols = [str(symbol).upper() for symbol in raw.get("symbols", [])][: strategy.universe_size]
    if len(symbols) != strategy.universe_size:
        raise ValueError("AegisFlow simulator requires exactly 10 configured symbols")
    return RuntimeConfig(
        symbols=symbols,
        rest_base=str(raw.get("rest_base", "https://data-api.binance.vision")).rstrip("/"),
        depth_limit=int(raw.get("depth_limit", 20)),
        refresh_seconds=float(raw.get("refresh_seconds", 5.0)),
        history_samples=int(raw.get("history_samples", 120)),
        minimum_history_samples=int(raw.get("minimum_history_samples", 24)),
        starting_cash_usdt=_decimal(raw.get("starting_cash_usdt"), Decimal("100")),
        pending_entry_minutes=int(raw.get("pending_entry_minutes", 45)),
        fee_bps_per_side=_decimal(raw.get("fee_bps_per_side"), Decimal("10")),
        strategy=strategy,
    )


def _fetch_tick_sizes(session: requests.Session, config: RuntimeConfig) -> dict[str, Decimal]:
    ticks: dict[str, Decimal] = {}
    for symbol in config.symbols:
        response = session.get(
            f"{config.rest_base}/api/v3/exchangeInfo",
            params={"symbol": symbol},
            timeout=15,
        )
        response.raise_for_status()
        symbols = response.json().get("symbols", [])
        if not symbols:
            raise ValueError(f"missing exchange information for {symbol}")
        price_filter = next(
            item
            for item in symbols[0].get("filters", [])
            if item.get("filterType") == "PRICE_FILTER"
        )
        tick = _decimal(price_filter.get("tickSize"))
        if tick <= 0:
            raise ValueError(f"invalid tick size for {symbol}")
        ticks[symbol] = tick
    return ticks


def _history_stats(history: deque[Decimal]) -> tuple[Decimal, Decimal, Decimal]:
    if len(history) < 2:
        return Decimal("999"), Decimal("0"), Decimal("0")
    values = [float(value) for value in history]
    returns = [values[index] / values[index - 1] - 1.0 for index in range(1, len(values))]
    volatility_bps = (
        Decimal(str(statistics.pstdev(returns) * 10_000.0)) if returns else Decimal("0")
    )
    latest = history[-1]
    range_bps = (
        (max(history) - min(history)) / latest * Decimal("10000") if latest > 0 else Decimal("0")
    )
    lookback = history[max(0, len(history) - 12)]
    trend_bps = (
        (latest / lookback - Decimal("1")) * Decimal("10000") if lookback > 0 else Decimal("0")
    )
    return volatility_bps, range_bps, trend_bps


def _shadow_outputs(
    snapshot: BookSnapshot,
    history: deque[Decimal],
    config: RuntimeConfig,
) -> dict[str, Decimal]:
    volatility_bps, range_bps, trend_bps = _history_stats(history)
    warmup = _clamp(Decimal(len(history)) / Decimal(max(1, config.minimum_history_samples)))
    spread_quality = _clamp(
        Decimal("1")
        - snapshot.spread_bps / max(config.strategy.maximum_relative_spread_bps, Decimal("0.01"))
    )
    depth_notional = min(snapshot.bid_depth_notional, snapshot.ask_depth_notional)
    depth_quality = _clamp(depth_notional / Decimal("25000"))
    range_quality = _clamp(range_bps / max(config.strategy.default_take_profit_bps, Decimal("1")))
    direction = _clamp(
        Decimal("0.50") + trend_bps / Decimal("40") + snapshot.depth_imbalance * Decimal("0.25")
    )
    volatility_risk = _clamp(volatility_bps / Decimal("35"))

    tp_raw = Decimal("0.05") + Decimal("2.0") * direction * range_quality
    stop_raw = (
        Decimal("0.05")
        + Decimal("0.70") * (Decimal("1") - direction)
        + Decimal("0.50") * volatility_risk
    )
    timeout_raw = Decimal("0.05") + Decimal("0.80") * (Decimal("1") - range_quality)
    total = tp_raw + stop_raw + timeout_raw
    p_tp = tp_raw / total
    p_stop = stop_raw / total
    p_timeout = Decimal("1") - p_tp - p_stop
    p_entry = _clamp(
        Decimal("0.20")
        + Decimal("0.45") * range_quality
        + Decimal("0.20") * spread_quality
        + Decimal("0.15") * depth_quality
    )
    uncertainty = _clamp(
        Decimal("0.02")
        + Decimal("0.10") * (Decimal("1") - warmup)
        + Decimal("0.05") * (Decimal("1") - spread_quality)
        + Decimal("0.05") * (Decimal("1") - depth_quality)
    )
    mfe = _clamp(
        max(config.strategy.minimum_take_profit_bps, range_bps * Decimal("0.75")),
        config.strategy.minimum_take_profit_bps,
        config.strategy.maximum_take_profit_bps,
    )
    mae = _clamp(
        max(config.strategy.minimum_stop_loss_bps, volatility_bps * Decimal("1.5")),
        config.strategy.minimum_stop_loss_bps,
        config.strategy.maximum_stop_loss_bps,
    )
    return {
        "p_entry": p_entry,
        "p_tp": p_tp,
        "p_stop": p_stop,
        "p_timeout": p_timeout,
        "timeout_bps": trend_bps - volatility_bps,
        "mfe": mfe,
        "mae": mae,
        "uncertainty": uncertainty,
        "volatility_bps": volatility_bps,
        "range_bps": range_bps,
    }


def _row(
    snapshot: BookSnapshot,
    history: deque[Decimal],
    tick: Decimal,
    config: RuntimeConfig,
) -> dict[str, object]:
    output = _shadow_outputs(snapshot, history, config)
    ready = len(history) >= config.minimum_history_samples
    return {
        "timestamp": snapshot.timestamp.isoformat(),
        "symbol": snapshot.symbol,
        "bid_price": str(snapshot.bid_price),
        "ask_price": str(snapshot.ask_price),
        "tick_size": str(tick),
        "microprice": str(snapshot.microprice),
        "relative_spread_bps": str(snapshot.spread_bps),
        "depth_imbalance": str(snapshot.depth_imbalance),
        "stale_flag": False,
        "gap_flag": False,
        "_aegis_model_ready": ready,
        "_aegis_p_entry_fill": str(output["p_entry"]),
        "_aegis_p_take_profit_first": str(output["p_tp"]),
        "_aegis_p_stop_first": str(output["p_stop"]),
        "_aegis_p_timeout": str(output["p_timeout"]),
        "_aegis_expected_timeout_bps": str(output["timeout_bps"]),
        "_aegis_mfe_q50_bps": str(output["mfe"]),
        "_aegis_mae_q95_bps": str(output["mae"]),
        "_aegis_uncertainty": str(output["uncertainty"]),
        "_aegis_take_profit_bps": str(output["mfe"]),
        "_aegis_stop_loss_bps": str(output["mae"]),
        "_shadow_volatility_bps": str(output["volatility_bps"]),
        "_shadow_range_bps": str(output["range_bps"]),
    }


def _live_feature_values(
    snapshot: BookSnapshot,
    history: deque[Decimal],
    previous_imbalance: Decimal | None,
) -> dict[str, float]:
    bid_ask_total = snapshot.bid_qty + snapshot.ask_qty
    imbalance_1 = (
        (snapshot.bid_qty - snapshot.ask_qty) / bid_ask_total if bid_ask_total > 0 else Decimal("0")
    )
    return_1 = Decimal("0")
    return_10 = Decimal("0")
    if len(history) >= 2 and history[-2] > 0:
        return_1 = (history[-1] / history[-2] - Decimal("1")) * Decimal("10000")
    if len(history) >= 11 and history[-11] > 0:
        return_10 = (history[-1] / history[-11] - Decimal("1")) * Decimal("10000")
    return {
        "spread_bps": float(snapshot.spread_bps),
        "microprice_distance_bps": float(
            (snapshot.microprice / snapshot.mid - Decimal("1")) * Decimal("10000")
        ),
        "imbalance_1": float(imbalance_1),
        "imbalance_20": float(snapshot.depth_imbalance),
        "log_bid_notional_20": float(np.log1p(float(snapshot.bid_depth_notional))),
        "log_ask_notional_20": float(np.log1p(float(snapshot.ask_depth_notional))),
        "mid_return_1s_bps": float(return_1),
        "mid_return_10s_bps": float(return_10),
        "order_flow_imbalance": float(
            snapshot.depth_imbalance - (previous_imbalance or snapshot.depth_imbalance)
        ),
    }


def _checkpoint_vector(
    predictor: AegisFlowCheckpointPredictor,
    symbol: str,
    values: dict[str, float],
) -> np.ndarray:
    vector: list[float] = []
    for name in predictor.feature_names:
        if name in BASE_FEATURES:
            vector.append(values[name])
        elif name.startswith("symbol_"):
            vector.append(1.0 if name == f"symbol_{symbol}" else 0.0)
        else:
            raise ValueError(f"unsupported checkpoint feature: {name}")
    return np.asarray(vector, dtype=np.float32)


def _market_frame(
    session: requests.Session,
    config: RuntimeConfig,
    ticks: dict[str, Decimal],
    histories: dict[str, deque[Decimal]],
    predictor: AegisFlowCheckpointPredictor | None,
    model_histories: dict[str, deque[np.ndarray]],
    previous_imbalances: dict[str, Decimal],
) -> tuple[pd.DataFrame, dict[str, BookSnapshot]]:
    rows: list[dict[str, object]] = []
    snapshots: dict[str, BookSnapshot] = {}
    for symbol in config.symbols:
        snapshot = _fetch_depth(session, config, symbol)
        snapshots[symbol] = snapshot
        histories.setdefault(symbol, deque(maxlen=config.history_samples)).append(snapshot.mid)
        row = _row(snapshot, histories[symbol], ticks[symbol], config)
        if predictor is not None:
            values = _live_feature_values(
                snapshot,
                histories[symbol],
                previous_imbalances.get(symbol),
            )
            previous_imbalances[symbol] = snapshot.depth_imbalance
            model_history = model_histories.setdefault(
                symbol,
                deque(maxlen=predictor.sequence_length),
            )
            model_history.append(_checkpoint_vector(predictor, symbol, values))
            if len(model_history) >= predictor.sequence_length:
                trained = predictor.predict_sequence(np.stack(model_history))
                row.update(
                    {
                        "_aegis_model_ready": True,
                        "_aegis_p_entry_fill": str(trained["p_entry"]),
                        "_aegis_p_take_profit_first": str(trained["p_tp"]),
                        "_aegis_p_stop_first": str(trained["p_stop"]),
                        "_aegis_p_timeout": str(trained["p_timeout"]),
                        "_aegis_expected_timeout_bps": str(trained["timeout_bps"]),
                        "_aegis_mfe_q50_bps": str(trained["mfe"]),
                        "_aegis_mae_q95_bps": str(trained["mae"]),
                        "_aegis_uncertainty": str(trained["uncertainty"]),
                        "_aegis_take_profit_bps": str(trained["mfe"]),
                        "_aegis_stop_loss_bps": str(trained["mae"]),
                    }
                )
        rows.append(row)
    return pd.DataFrame(rows), snapshots


def _scan(state: PaperState, frame: pd.DataFrame, config: RuntimeConfig) -> None:
    selector = AegisFlowStrategy(config.strategy, "MULTI")
    selected = selector.select_pair(frame)
    if selected is None:
        state.phase = "scan"
        state.status = "NO_TRADE: no high-selectivity AegisFlow candidate"
        return
    row = frame[frame["symbol"] == selected.symbol].iloc[0]
    strategy = AegisFlowStrategy(config.strategy, selected.symbol)
    signal = strategy.propose(row, has_position=False)
    if signal.side != SignalSide.BUY:
        state.status = f"NO_TRADE: {selected.symbol} {signal.reason}"
        return
    now = datetime.fromisoformat(str(row["timestamp"])).astimezone(UTC)
    state.pending = PendingEntry(
        symbol=selected.symbol,
        created_at=now,
        expires_at=now + timedelta(minutes=config.pending_entry_minutes),
        limit_price=_decimal(signal.metadata.get("requested_limit_price")),
        confidence=signal.confidence,
        expected_utility_bps=selected.expected_utility_bps,
    )
    state.submitted_entries += 1
    state.phase = "pending_entry"
    state.status = f"pending {selected.symbol} at {state.pending.limit_price}"


def _update_pending(
    state: PaperState,
    snapshots: dict[str, BookSnapshot],
    config: RuntimeConfig,
) -> None:
    pending = state.pending
    if pending is None:
        return
    snapshot = snapshots.get(pending.symbol)
    if snapshot is None:
        state.status = f"pending {pending.symbol}; missing snapshot"
        return
    if snapshot.timestamp >= pending.expires_at:
        state.expired_entries += 1
        state.pending = None
        state.phase = "scan"
        state.status = f"expired pending entry {pending.symbol}"
        return
    if snapshot.ask_price > pending.limit_price:
        state.status = f"pending {pending.symbol}; ask {snapshot.ask_price} > {pending.limit_price}"
        return
    fee = config.fee_bps_per_side / Decimal("10000")
    quantity = state.cash_usdt / (pending.limit_price * (Decimal("1") + fee))
    state.position = Position(
        symbol=pending.symbol,
        entry_time=snapshot.timestamp,
        entry_price=pending.limit_price,
        quantity=quantity,
        entry_cost=state.cash_usdt,
        strategy=AegisFlowStrategy(config.strategy, pending.symbol),
    )
    state.cash_usdt = Decimal("0")
    state.pending = None
    state.phase = "holding"
    state.status = f"filled paper entry {state.position.symbol}"


def _close_position(
    state: PaperState,
    snapshot: BookSnapshot,
    exit_price: Decimal,
    reason: str,
    config: RuntimeConfig,
) -> None:
    position = state.position
    if position is None:
        return
    fee = config.fee_bps_per_side / Decimal("10000")
    proceeds = position.quantity * exit_price * (Decimal("1") - fee)
    net_bps = (proceeds / position.entry_cost - Decimal("1")) * Decimal("10000")
    state.closed_trades.append(
        {
            "symbol": position.symbol,
            "entry_time": position.entry_time.isoformat(),
            "exit_time": snapshot.timestamp.isoformat(),
            "entry_price": str(position.entry_price),
            "exit_price": str(exit_price),
            "net_bps": str(net_bps),
            "pnl_usdt": str(proceeds - position.entry_cost),
            "reason": reason,
        }
    )
    state.cash_usdt = proceeds
    state.position = None
    state.phase = "scan"
    state.status = f"closed via {reason}; net {net_bps:.2f} bps"


def _update_position(
    state: PaperState,
    frame: pd.DataFrame,
    snapshots: dict[str, BookSnapshot],
    config: RuntimeConfig,
) -> None:
    position = state.position
    if position is None:
        return
    snapshot = snapshots.get(position.symbol)
    rows = frame[frame["symbol"] == position.symbol]
    if snapshot is None or rows.empty:
        state.status = f"holding {position.symbol}; missing market row"
        return
    row = rows.iloc[0].copy()
    row["_aegis_entry_price"] = str(position.entry_price)
    signal = position.strategy.propose(row, has_position=True)
    decision = position.strategy.last_decision
    if signal.side == SignalSide.SELL:
        reason = str(signal.metadata.get("exit_reason", "model_exit"))
        _close_position(state, snapshot, snapshot.bid_price, reason, config)
        return
    if decision is None:
        state.status = f"holding {position.symbol}; model plan unavailable"
        return
    state.phase = "holding"
    state.status = (
        f"holding {position.symbol}; stop {decision.adaptive_stop_price}; "
        f"target {decision.take_profit_price}"
    )


def _equity(
    state: PaperState, snapshots: dict[str, BookSnapshot], config: RuntimeConfig
) -> Decimal:
    if state.position is None:
        return state.cash_usdt
    snapshot = snapshots.get(state.position.symbol)
    if snapshot is None:
        return state.position.entry_cost
    fee = config.fee_bps_per_side / Decimal("10000")
    return state.position.quantity * snapshot.bid_price * (Decimal("1") - fee)


def _render(
    state: PaperState,
    frame: pd.DataFrame,
    snapshots: dict[str, BookSnapshot],
    config: RuntimeConfig,
    model_mode: str,
) -> Group:
    equity = _equity(state, snapshots, config)
    header = Panel(
        f"AegisFlow | PAPER ONLY | {model_mode} | {datetime.now(UTC).isoformat()}\n"
        f"phase={state.phase} | {state.status}",
        style="bold cyan",
    )
    account = Table(title="Paper Account", expand=True)
    account.add_column("Cash USDT")
    account.add_column("Equity USDT")
    account.add_column("Entries")
    account.add_column("Expired")
    account.add_column("Closed")
    account.add_row(
        f"{state.cash_usdt:.4f}",
        f"{equity:.4f}",
        str(state.submitted_entries),
        str(state.expired_entries),
        str(len(state.closed_trades)),
    )

    active = Table(title="Active State", expand=True)
    active.add_column("Type")
    active.add_column("Symbol")
    active.add_column("Entry / Limit")
    active.add_column("Stop")
    active.add_column("Target")
    if state.pending is not None:
        active.add_row("pending", state.pending.symbol, str(state.pending.limit_price), "-", "-")
    elif state.position is not None:
        decision = state.position.strategy.last_decision
        active.add_row(
            "position",
            state.position.symbol,
            str(state.position.entry_price),
            "-" if decision is None else str(decision.adaptive_stop_price),
            "-" if decision is None else str(decision.take_profit_price),
        )
    else:
        active.add_row("scan", "-", "-", "-", "-")

    candidates = Table(title="Ten-Pair AegisFlow Candidates", expand=True)
    for column in ("Pair", "Utility", "P(fill)", "P(TP)", "P(SL)", "Uncertainty", "Status"):
        candidates.add_column(column)
    selector = AegisFlowStrategy(config.strategy, "MULTI")
    for candidate in selector.rank_pairs(frame):
        candidates.add_row(
            candidate.symbol,
            f"{candidate.expected_utility_bps:.2f}",
            f"{candidate.model.entry_fill_probability:.3f}",
            f"{candidate.model.take_profit_first_probability:.3f}",
            f"{candidate.model.stop_first_probability:.3f}",
            f"{candidate.model.uncertainty:.3f}",
            "ELIGIBLE" if candidate.eligible else ",".join(candidate.reasons[:2]),
        )

    recent = Table(title="Recent Closed Paper Trades", expand=True)
    for column in ("Pair", "Net bps", "PnL", "Reason"):
        recent.add_column(column)
    for trade in state.closed_trades[-6:]:
        recent.add_row(
            str(trade["symbol"]),
            f"{_decimal(trade['net_bps']):.2f}",
            f"{_decimal(trade['pnl_usdt']):.4f}",
            str(trade["reason"]),
        )
    if not state.closed_trades:
        recent.add_row("-", "-", "-", "-")
    safety = Panel(
        "Public REST data only. No authenticated endpoint exists in this script. "
        "SHADOW probabilities are heuristics; TRAINED mode uses a local research checkpoint. "
        "Touch fills are optimistic and do not model queue priority.",
        title="Safety / Fidelity",
        style="yellow",
    )
    return Group(header, account, active, candidates, recent, safety)


def _write_state(path: Path, state: PaperState, frame: pd.DataFrame, model_mode: str) -> None:
    payload = {
        "mode": "aegis_flow_shadow_paper_sim",
        "paper_only": True,
        "model_mode": model_mode,
        "phase": state.phase,
        "status": state.status,
        "cash_usdt": str(state.cash_usdt),
        "submitted_entries": state.submitted_entries,
        "expired_entries": state.expired_entries,
        "closed_trades": state.closed_trades,
        "latest_rows": frame.to_dict(orient="records"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Refreshing AegisFlow real-time paper simulator.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/aegis-flow.high-selectivity.research.yaml"),
    )
    parser.add_argument("--iterations", type=int, default=0, help="Zero runs until interrupted.")
    parser.add_argument("--refresh-seconds", type=float)
    parser.add_argument("--state-json", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--no-screen", action="store_true")
    args = parser.parse_args()

    config = _load_config(args.config)
    if args.refresh_seconds is not None:
        config = RuntimeConfig(**{**config.__dict__, "refresh_seconds": args.refresh_seconds})
    state = PaperState(cash_usdt=config.starting_cash_usdt)
    histories: dict[str, deque[Decimal]] = {}
    model_histories: dict[str, deque[np.ndarray]] = {}
    previous_imbalances: dict[str, Decimal] = {}
    session = requests.Session()
    ticks = _fetch_tick_sizes(session, config)
    predictor = (
        AegisFlowCheckpointPredictor(args.checkpoint) if args.checkpoint is not None else None
    )
    if predictor is not None and args.refresh_seconds is None and config.refresh_seconds != 1.0:
        config = RuntimeConfig(**{**config.__dict__, "refresh_seconds": 1.0})
    model_mode = "TRAINED CHECKPOINT" if predictor is not None else "SHADOW MODEL (UNTRAINED)"
    console = Console()
    iterations = 0

    try:
        with Live(
            console=console,
            screen=not args.no_screen,
            refresh_per_second=4,
            transient=False,
        ) as live:
            while args.iterations <= 0 or iterations < args.iterations:
                started = time.monotonic()
                try:
                    frame, snapshots = _market_frame(
                        session,
                        config,
                        ticks,
                        histories,
                        predictor,
                        model_histories,
                        previous_imbalances,
                    )
                    if state.pending is not None:
                        _update_pending(state, snapshots, config)
                    elif state.position is not None:
                        _update_position(state, frame, snapshots, config)
                    else:
                        _scan(state, frame, config)
                    live.update(
                        _render(state, frame, snapshots, config, model_mode),
                        refresh=True,
                    )
                    if args.state_json is not None:
                        _write_state(args.state_json, state, frame, model_mode)
                except (requests.RequestException, ValueError, KeyError) as exc:
                    state.status = f"NO_TRADE: market-data error: {exc}"
                    live.update(Panel(state.status, style="bold red"), refresh=True)
                iterations += 1
                delay = max(0.0, config.refresh_seconds - (time.monotonic() - started))
                if delay and (args.iterations <= 0 or iterations < args.iterations):
                    time.sleep(delay)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

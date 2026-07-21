#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import pandas as pd
import requests
import yaml
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from quantbot.domain.signals import SignalSide
from quantbot.strategy.orderbook_stability import (
    OrderBookStabilityConfig,
    OrderBookStabilityStrategy,
)


@dataclass
class RuntimeConfig:
    starting_cash_usdt: Decimal
    refresh_seconds: float
    rest_base: str
    symbols: list[str]
    depth_limit: int
    history_samples: int
    min_history_samples: int
    max_pending_minutes: int
    max_volatility_bps: Decimal
    min_depth_notional_usdt: Decimal
    strategy: OrderBookStabilityConfig


@dataclass
class BookSnapshot:
    symbol: str
    timestamp: datetime
    bid_price: Decimal
    bid_qty: Decimal
    ask_price: Decimal
    ask_qty: Decimal
    bid_depth_qty: Decimal
    ask_depth_qty: Decimal
    bid_depth_notional: Decimal
    ask_depth_notional: Decimal
    update_id: int

    @property
    def mid(self) -> Decimal:
        return (self.bid_price + self.ask_price) / Decimal("2")

    @property
    def spread_bps(self) -> Decimal:
        if self.mid <= 0:
            return Decimal("9999")
        return (self.ask_price - self.bid_price) / self.mid * Decimal("10000")

    @property
    def depth_imbalance(self) -> Decimal:
        total = self.bid_depth_qty + self.ask_depth_qty
        if total <= 0:
            return Decimal("0")
        return (self.bid_depth_qty - self.ask_depth_qty) / total

    @property
    def microprice(self) -> Decimal:
        total = self.bid_qty + self.ask_qty
        if total <= 0:
            return self.mid
        return (self.ask_price * self.bid_qty + self.bid_price * self.ask_qty) / total


@dataclass
class PendingBuy:
    symbol: str
    created_at: datetime
    limit_price: Decimal
    stable_price: Decimal
    expires_at: datetime
    signal_reason: str


@dataclass
class Position:
    symbol: str
    entry_time: datetime
    entry_price: Decimal
    qty: Decimal
    entry_value_usdt: Decimal
    target_price: Decimal
    timeout_at: datetime


@dataclass
class PaperState:
    starting_cash_usdt: Decimal
    cash_usdt: Decimal
    pending_buy: PendingBuy | None = None
    position: Position | None = None
    closed_trades: list[dict[str, Any]] = field(default_factory=list)
    status: str = "starting"
    last_error: str | None = None
    phase: str = "scan"


def _decimal(value: object, default: Decimal = Decimal("0")) -> Decimal:
    try:
        if value is None:
            return default
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return default


def _clamp(value: Decimal, low: Decimal = Decimal("0"), high: Decimal = Decimal("1")) -> Decimal:
    return max(low, min(high, value))


def _load_config(path: Path) -> RuntimeConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    strategy_raw = raw.get("strategy") or {}
    symbols = [str(symbol).upper() for symbol in raw.get("symbols", [])]
    if not symbols:
        raise ValueError("order-book simulator config must define at least one symbol")
    strategy = OrderBookStabilityConfig(
        buy_offset_bps=_decimal(strategy_raw.get("buy_offset_bps"), Decimal("20")),
        take_profit_bps=_decimal(strategy_raw.get("take_profit_bps"), Decimal("40")),
        stable_phase_range_bps=_decimal(strategy_raw.get("stable_phase_range_bps"), Decimal("50")),
        horizon_hours=int(strategy_raw.get("horizon_hours", 4)),
        universe_size=int(strategy_raw.get("universe_size", 10)),
        min_stability_probability=_decimal(strategy_raw.get("min_stability_probability"), Decimal("0.65")),
        min_exit_probability=_decimal(strategy_raw.get("min_exit_probability"), Decimal("0.60")),
        min_pair_score=_decimal(strategy_raw.get("min_pair_score"), Decimal("0.55")),
        max_relative_spread_bps=_decimal(strategy_raw.get("max_relative_spread_bps"), Decimal("20")),
        max_depth_imbalance_abs=_decimal(strategy_raw.get("max_depth_imbalance_abs"), Decimal("0.80")),
        min_top_depth_qty=_decimal(strategy_raw.get("min_top_depth_qty"), Decimal("0")),
    )
    return RuntimeConfig(
        starting_cash_usdt=_decimal(raw.get("starting_cash_usdt"), Decimal("100")),
        refresh_seconds=float(raw.get("refresh_seconds", 10.0)),
        rest_base=str(raw.get("rest_base", "https://data-api.binance.vision")).rstrip("/"),
        symbols=symbols,
        depth_limit=int(raw.get("depth_limit", 20)),
        history_samples=int(raw.get("history_samples", 120)),
        min_history_samples=int(raw.get("min_history_samples", 8)),
        max_pending_minutes=int(raw.get("max_pending_minutes", 60)),
        max_volatility_bps=_decimal(raw.get("max_volatility_bps"), Decimal("35")),
        min_depth_notional_usdt=_decimal(raw.get("min_depth_notional_usdt"), Decimal("1000")),
        strategy=strategy,
    )


def _fetch_depth(session: requests.Session, cfg: RuntimeConfig, symbol: str) -> BookSnapshot:
    response = session.get(
        f"{cfg.rest_base}/api/v3/depth",
        params={"symbol": symbol, "limit": cfg.depth_limit},
        timeout=12,
    )
    response.raise_for_status()
    payload = response.json()
    bids = payload.get("bids") or []
    asks = payload.get("asks") or []
    if not bids or not asks:
        raise RuntimeError(f"{symbol}: empty order book")
    bid_price, bid_qty = _decimal(bids[0][0]), _decimal(bids[0][1])
    ask_price, ask_qty = _decimal(asks[0][0]), _decimal(asks[0][1])
    bid_depth_qty = sum((_decimal(level[1]) for level in bids), Decimal("0"))
    ask_depth_qty = sum((_decimal(level[1]) for level in asks), Decimal("0"))
    bid_depth_notional = sum((_decimal(price) * _decimal(qty) for price, qty in bids), Decimal("0"))
    ask_depth_notional = sum((_decimal(price) * _decimal(qty) for price, qty in asks), Decimal("0"))
    if bid_price <= 0 or ask_price <= 0 or ask_price < bid_price:
        raise RuntimeError(f"{symbol}: invalid top of book bid={bid_price} ask={ask_price}")
    return BookSnapshot(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        bid_price=bid_price,
        bid_qty=bid_qty,
        ask_price=ask_price,
        ask_qty=ask_qty,
        bid_depth_qty=bid_depth_qty,
        ask_depth_qty=ask_depth_qty,
        bid_depth_notional=bid_depth_notional,
        ask_depth_notional=ask_depth_notional,
        update_id=int(payload.get("lastUpdateId", 0)),
    )


def _volatility_bps(history: deque[Decimal]) -> Decimal:
    if len(history) < 3:
        return Decimal("999")
    returns: list[float] = []
    values = list(history)
    for previous, current in zip(values, values[1:]):
        if previous > 0 and current > 0:
            returns.append(math.log(float(current / previous)))
    if len(returns) < 2:
        return Decimal("999")
    return Decimal(str(statistics.pstdev(returns) * 10000.0))


def _range_bps(history: deque[Decimal]) -> Decimal:
    if len(history) < 2:
        return Decimal("0")
    high = max(history)
    low = min(history)
    latest = history[-1]
    if latest <= 0:
        return Decimal("0")
    return (high - low) / latest * Decimal("10000")


def _shadow_model_outputs(snapshot: BookSnapshot, history: deque[Decimal], cfg: RuntimeConfig) -> dict[str, Decimal]:
    spread_quality = _clamp(Decimal("1") - snapshot.spread_bps / max(cfg.strategy.max_relative_spread_bps, Decimal("0.01")))
    imbalance_quality = _clamp(Decimal("1") - abs(snapshot.depth_imbalance) / max(cfg.strategy.max_depth_imbalance_abs, Decimal("0.01")))
    vol_bps = _volatility_bps(history)
    volatility_quality = _clamp(Decimal("1") - vol_bps / max(cfg.max_volatility_bps, Decimal("0.01")))
    depth_notional = min(snapshot.bid_depth_notional, snapshot.ask_depth_notional)
    depth_quality = _clamp(depth_notional / max(cfg.min_depth_notional_usdt, Decimal("0.01")))
    warmup_quality = _clamp(Decimal(len(history)) / Decimal(max(cfg.min_history_samples, 1)))
    observed_range_bps = _range_bps(history)
    expected_range_bps = max(
        observed_range_bps,
        cfg.strategy.stable_phase_range_bps * (Decimal("0.75") + Decimal("0.50") * volatility_quality),
    )
    stability = _clamp(
        Decimal("0.10")
        + Decimal("0.28") * spread_quality
        + Decimal("0.24") * imbalance_quality
        + Decimal("0.24") * volatility_quality
        + Decimal("0.10") * depth_quality
        + Decimal("0.04") * warmup_quality
    )
    exit_probability = _clamp(
        Decimal("0.10")
        + Decimal("0.25") * stability
        + Decimal("0.25") * _clamp(expected_range_bps / cfg.strategy.stable_phase_range_bps)
        + Decimal("0.20") * spread_quality
        + Decimal("0.20") * depth_quality
    )
    pair_score = _clamp(
        Decimal("0.15")
        + Decimal("0.35") * stability
        + Decimal("0.20") * exit_probability
        + Decimal("0.20") * depth_quality
        + Decimal("0.10") * warmup_quality
    )
    return {
        "stability_probability": stability,
        "exit_probability": exit_probability,
        "pair_score": pair_score,
        "expected_range_bps": expected_range_bps,
        "volatility_bps": vol_bps,
        "depth_quality": depth_quality,
    }


def _row_from_snapshot(snapshot: BookSnapshot, history: deque[Decimal], cfg: RuntimeConfig) -> dict[str, object]:
    outputs = _shadow_model_outputs(snapshot, history, cfg)
    model_ready = len(history) >= cfg.min_history_samples
    return {
        "timestamp": snapshot.timestamp.isoformat(),
        "symbol": snapshot.symbol,
        "bid_price": str(snapshot.bid_price),
        "ask_price": str(snapshot.ask_price),
        "bid_qty": str(snapshot.bid_qty),
        "ask_qty": str(snapshot.ask_qty),
        "top_bid_qty": str(snapshot.bid_qty),
        "top_ask_qty": str(snapshot.ask_qty),
        "relative_spread_bps": str(snapshot.spread_bps),
        "depth_imbalance": str(snapshot.depth_imbalance),
        "microprice": str(snapshot.microprice),
        "order_flow_imbalance": "0",
        "stale_flag": False,
        "gap_flag": False,
        "_lob_model_ready": model_ready,
        "_lob_stability_probability": str(outputs["stability_probability"]),
        "_lob_exit_probability": str(outputs["exit_probability"]),
        "_lob_pair_score": str(outputs["pair_score"]),
        "_lob_expected_range_bps": str(outputs["expected_range_bps"]),
        "_lob_stable_price": str(snapshot.microprice),
        "_shadow_volatility_bps": str(outputs["volatility_bps"]),
        "_shadow_depth_quality": str(outputs["depth_quality"]),
    }


def _fetch_market_frame(
    session: requests.Session,
    cfg: RuntimeConfig,
    histories: dict[str, deque[Decimal]],
) -> tuple[pd.DataFrame, dict[str, BookSnapshot]]:
    snapshots: dict[str, BookSnapshot] = {}
    rows: list[dict[str, object]] = []
    for symbol in cfg.symbols[: cfg.strategy.universe_size]:
        snapshot = _fetch_depth(session, cfg, symbol)
        snapshots[symbol] = snapshot
        histories.setdefault(symbol, deque(maxlen=cfg.history_samples)).append(snapshot.mid)
        rows.append(_row_from_snapshot(snapshot, histories[symbol], cfg))
    return pd.DataFrame(rows), snapshots


def _candidate_signal(row: pd.Series, cfg: RuntimeConfig) -> tuple[OrderBookStabilityStrategy, Any]:
    symbol = str(row["symbol"])
    strategy = OrderBookStabilityStrategy(cfg.strategy, symbol)
    signal = strategy.propose(row, has_position=False)
    return strategy, signal


def _open_pending_buy(state: PaperState, row: pd.Series, signal_reason: str, cfg: RuntimeConfig) -> None:
    symbol = str(row["symbol"])
    stable_price = _decimal(row.get("_lob_stable_price"))
    limit_price = stable_price * (Decimal("1") - cfg.strategy.buy_offset_bps / Decimal("10000"))
    now = datetime.fromisoformat(str(row["timestamp"])).astimezone(timezone.utc)
    state.pending_buy = PendingBuy(
        symbol=symbol,
        created_at=now,
        limit_price=limit_price,
        stable_price=stable_price,
        expires_at=now + timedelta(minutes=cfg.max_pending_minutes),
        signal_reason=signal_reason,
    )
    state.phase = "pending_buy"
    state.status = f"waiting passive buy touch {symbol} <= {limit_price}"


def _fill_buy_if_touched(state: PaperState, snapshots: dict[str, BookSnapshot], cfg: RuntimeConfig) -> None:
    pending = state.pending_buy
    if pending is None:
        return
    snapshot = snapshots.get(pending.symbol)
    now = datetime.now(timezone.utc)
    if snapshot is None:
        state.status = f"waiting for {pending.symbol} book"
        return
    if snapshot.timestamp >= pending.expires_at:
        state.status = f"pending buy expired {pending.symbol}"
        state.pending_buy = None
        state.phase = "scan"
        return
    if snapshot.ask_price > pending.limit_price:
        state.status = f"pending buy {pending.symbol}; ask {snapshot.ask_price} above {pending.limit_price}"
        return
    qty = state.cash_usdt / pending.limit_price if pending.limit_price > 0 else Decimal("0")
    target_price = pending.limit_price * (Decimal("1") + cfg.strategy.take_profit_bps / Decimal("10000"))
    state.position = Position(
        symbol=pending.symbol,
        entry_time=snapshot.timestamp,
        entry_price=pending.limit_price,
        qty=qty,
        entry_value_usdt=state.cash_usdt,
        target_price=target_price,
        timeout_at=snapshot.timestamp + timedelta(hours=cfg.strategy.horizon_hours),
    )
    state.cash_usdt = Decimal("0")
    state.pending_buy = None
    state.phase = "holding"
    state.status = f"filled paper buy {pending.symbol}; target {target_price}"


def _close_position(
    state: PaperState,
    *,
    snapshot: BookSnapshot,
    exit_price: Decimal,
    reason: str,
) -> None:
    position = state.position
    if position is None:
        return
    gross_bps = (exit_price / position.entry_price - Decimal("1")) * Decimal("10000")
    exit_value = position.qty * exit_price
    pnl_usdt = exit_value - position.entry_value_usdt
    state.cash_usdt = exit_value
    state.closed_trades.append(
        {
            "symbol": position.symbol,
            "entry_time": position.entry_time.isoformat(),
            "exit_time": snapshot.timestamp.isoformat(),
            "entry_price": str(position.entry_price),
            "exit_price": str(exit_price),
            "gross_bps": str(gross_bps),
            "pnl_usdt": str(pnl_usdt),
            "reason": reason,
            "is_win": gross_bps > 0,
        }
    )
    state.position = None
    state.phase = "scan"
    state.status = f"closed {position.symbol} via {reason}"


def _update_position(
    state: PaperState,
    frame: pd.DataFrame,
    snapshots: dict[str, BookSnapshot],
    cfg: RuntimeConfig,
) -> None:
    position = state.position
    if position is None:
        return
    snapshot = snapshots.get(position.symbol)
    if snapshot is None:
        state.status = f"holding {position.symbol}; missing book"
        return
    rows = frame[frame["symbol"] == position.symbol]
    if rows.empty:
        state.status = f"holding {position.symbol}; missing model row"
        return
    row = rows.iloc[0].copy()
    row["_lob_entry_price"] = str(position.entry_price)
    signal = OrderBookStabilityStrategy(cfg.strategy, position.symbol).propose(row, has_position=True)
    if signal.side == SignalSide.SELL and snapshot.bid_price >= position.target_price:
        _close_position(state, snapshot=snapshot, exit_price=position.target_price, reason="target_40bps")
        return
    if snapshot.timestamp >= position.timeout_at:
        _close_position(state, snapshot=snapshot, exit_price=snapshot.bid_price, reason="four_hour_timeout_bid")
        return
    state.phase = "holding"
    state.status = f"holding {position.symbol}; target {position.target_price}; model {signal.side.value}"


def _scan_for_candidate(state: PaperState, frame: pd.DataFrame, cfg: RuntimeConfig) -> None:
    if state.position is not None or state.pending_buy is not None:
        return
    selector = OrderBookStabilityStrategy(cfg.strategy, "MULTI")
    selected = selector.select_pair(frame)
    if selected is None:
        state.phase = "scan"
        state.status = "NO_TRADE: no eligible stable 10-pair candidate"
        return
    row = frame[frame["symbol"] == selected.symbol].iloc[0]
    _, signal = _candidate_signal(row, cfg)
    if signal.side != SignalSide.BUY:
        state.phase = "scan"
        state.status = f"NO_TRADE: {selected.symbol} {signal.reason}"
        return
    _open_pending_buy(state, row, signal.reason, cfg)


def _equity(state: PaperState, snapshots: dict[str, BookSnapshot]) -> tuple[Decimal, Decimal]:
    if state.position is None:
        return state.cash_usdt, Decimal("0")
    snapshot = snapshots.get(state.position.symbol)
    if snapshot is None:
        return state.position.entry_value_usdt, Decimal("0")
    gross_bps = (snapshot.bid_price / state.position.entry_price - Decimal("1")) * Decimal("10000")
    equity = state.position.qty * snapshot.bid_price
    return equity, gross_bps


def _render(
    *,
    state: PaperState,
    frame: pd.DataFrame | None,
    snapshots: dict[str, BookSnapshot],
    cfg: RuntimeConfig,
    started_at: datetime,
) -> Group:
    now = datetime.now(timezone.utc)
    equity, open_bps = _equity(state, snapshots)
    total_bps = (equity / state.starting_cash_usdt - Decimal("1")) * Decimal("10000") if state.starting_cash_usdt > 0 else Decimal("0")
    wins = sum(1 for trade in state.closed_trades if trade["is_win"])
    losses = len(state.closed_trades) - wins

    header_grid = Table.grid(expand=True)
    header_grid.add_column(justify="left")
    header_grid.add_column(justify="right")
    header_grid.add_row("Mode", "[bold yellow]ORDER-BOOK PAPER SIM - NO EXCHANGE ORDERS[/bold yellow]")
    header_grid.add_row("Started", started_at.strftime("%Y-%m-%d %H:%M:%S UTC"))
    header_grid.add_row("Updated", now.strftime("%Y-%m-%d %H:%M:%S UTC"))
    header_grid.add_row("Phase", state.phase)
    header_grid.add_row("Status", state.status)
    header_grid.add_row("Model", "shadow_orderbook_stability_proxy; replace with trained L2 DL outputs")
    if state.last_error:
        header_grid.add_row("Last error", f"[red]{state.last_error}[/red]")

    account = Table(title="Paper Account", expand=True)
    for column in ("Start", "Equity", "Total bps", "Open bps", "Cash", "Wins", "Losses"):
        account.add_column(column, justify="right")
    account.add_row(
        f"{state.starting_cash_usdt:.2f}",
        f"{equity:.2f}",
        f"[{'green' if total_bps >= 0 else 'red'}]{total_bps:.2f}[/]",
        f"[{'green' if open_bps >= 0 else 'red'}]{open_bps:.2f}[/]",
        f"{state.cash_usdt:.2f}",
        f"[green]{wins}[/green]",
        f"[red]{losses}[/red]",
    )

    phase = Table(title="Pending / Position", expand=True)
    for column in ("Kind", "Symbol", "Entry/Limit", "Target", "Qty", "Deadline"):
        phase.add_column(column, justify="right")
    if state.pending_buy is not None:
        pending = state.pending_buy
        phase.add_row(
            "pending_buy",
            pending.symbol,
            f"{pending.limit_price:.8g}",
            "-",
            "-",
            pending.expires_at.strftime("%H:%M:%S UTC"),
        )
    elif state.position is not None:
        position = state.position
        phase.add_row(
            "holding",
            position.symbol,
            f"{position.entry_price:.8g}",
            f"{position.target_price:.8g}",
            f"{position.qty:.8f}",
            position.timeout_at.strftime("%H:%M:%S UTC"),
        )
    else:
        phase.add_row("scan", "-", "-", "-", "-", "-")

    candidates = Table(title="Latest 10-Pair Order-Book Candidates", expand=True)
    for column in ("Rank", "Symbol", "Bid", "Ask", "Spread", "Stable", "Exit", "Range", "Score", "State"):
        candidates.add_column(column, justify="right")
    if frame is not None and not frame.empty:
        selector = OrderBookStabilityStrategy(cfg.strategy, "MULTI")
        ranked = selector.rank_pairs(frame)
        for rank, candidate in enumerate(ranked[:10], start=1):
            row = frame[frame["symbol"] == candidate.symbol].iloc[0]
            style = "green" if candidate.eligible else "dim"
            candidates.add_row(
                str(rank),
                candidate.symbol,
                f"{_decimal(row.get('bid_price')):.8g}",
                f"{_decimal(row.get('ask_price')):.8g}",
                f"{_decimal(row.get('relative_spread_bps')):.2f}",
                f"[{style}]{candidate.stability_probability:.3f}[/]",
                f"[{style}]{candidate.exit_probability:.3f}[/]",
                f"{candidate.expected_range_bps:.2f}",
                f"{candidate.score:.3f}",
                "eligible" if candidate.eligible else ",".join(candidate.reasons[:2]),
            )
    else:
        candidates.add_row("-", "-", "-", "-", "-", "-", "-", "-", "-", "waiting")

    trades = Table(title="Recent Closed Paper Trades", expand=True)
    for column in ("#", "Symbol", "Reason", "Entry", "Exit", "Gross bps", "PnL"):
        trades.add_column(column, justify="right")
    if state.closed_trades:
        for idx, trade in enumerate(state.closed_trades[-6:], start=max(1, len(state.closed_trades) - 5)):
            color = "green" if trade["is_win"] else "red"
            trades.add_row(
                str(idx),
                str(trade["symbol"]),
                str(trade["reason"]),
                str(trade["entry_price"]),
                str(trade["exit_price"]),
                f"[{color}]{_decimal(trade['gross_bps']):.2f}[/]",
                f"[{color}]{_decimal(trade['pnl_usdt']):.4f}[/]",
            )
    else:
        trades.add_row("-", "-", "-", "-", "-", "-", "-")

    warning = Panel(
        Text(
            "Research-only public-depth simulator. It does not submit, cancel, or sign orders. "
            "The default model is a transparent shadow proxy until a trained L2 deep model exists.",
            style="yellow",
        ),
        title="Safety",
        border_style="yellow",
    )
    return Group(Panel(header_grid, title="Quantbot Order-Book Stability Simulator", border_style="magenta"), account, phase, candidates, trades, warning)


def _jsonify(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, deque):
        return list(value)
    if hasattr(value, "item"):
        return value.item()
    return value


def _write_state_json(
    path: Path,
    *,
    state: PaperState,
    frame: pd.DataFrame | None,
    snapshots: dict[str, BookSnapshot],
    started_at: datetime,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "orderbook_stability_paper_sim",
        "paper_only": True,
        "exchange_orders": "disabled",
        "started_at": started_at.isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "state": asdict(state),
        "top_candidates": [] if frame is None else frame.head(10).to_dict(orient="records"),
        "snapshots": {symbol: asdict(snapshot) for symbol, snapshot in snapshots.items()},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_jsonify), encoding="utf-8")
    tmp.replace(path)


def run_simulator(
    config_path: Path,
    iterations: int | None,
    refresh_seconds: float | None,
    state_json: Path | None,
    no_screen: bool,
) -> None:
    cfg = _load_config(config_path)
    if refresh_seconds is not None:
        cfg.refresh_seconds = refresh_seconds
    state = PaperState(starting_cash_usdt=cfg.starting_cash_usdt, cash_usdt=cfg.starting_cash_usdt)
    histories: dict[str, deque[Decimal]] = {}
    snapshots: dict[str, BookSnapshot] = {}
    frame: pd.DataFrame | None = None
    session = requests.Session()
    started_at = datetime.now(timezone.utc)

    def tick() -> None:
        nonlocal frame, snapshots
        frame, snapshots = _fetch_market_frame(session, cfg, histories)
        if state.position is not None:
            _update_position(state, frame, snapshots, cfg)
        elif state.pending_buy is not None:
            _fill_buy_if_touched(state, snapshots, cfg)
        else:
            _scan_for_candidate(state, frame, cfg)
        state.last_error = None

    def write_state() -> None:
        if state_json is not None:
            _write_state_json(state_json, state=state, frame=frame, snapshots=snapshots, started_at=started_at)

    if no_screen:
        loop = 0
        while iterations is None or loop < iterations:
            try:
                tick()
            except Exception as exc:  # noqa: BLE001 - keep the simulator alive.
                state.last_error = str(exc)
                state.status = "error; retrying"
            write_state()
            loop += 1
            if iterations is not None and loop >= iterations:
                break
            time.sleep(cfg.refresh_seconds)
        return

    with Live(
        _render(state=state, frame=frame, snapshots=snapshots, cfg=cfg, started_at=started_at),
        refresh_per_second=4,
        screen=True,
    ) as live:
        loop = 0
        while iterations is None or loop < iterations:
            try:
                tick()
            except Exception as exc:  # noqa: BLE001 - keep the simulator alive.
                state.last_error = str(exc)
                state.status = "error; retrying"
            write_state()
            live.update(_render(state=state, frame=frame, snapshots=snapshots, cfg=cfg, started_at=started_at))
            loop += 1
            if iterations is not None and loop >= iterations:
                break
            time.sleep(cfg.refresh_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time public order-book stability paper simulator.")
    parser.add_argument("--config", type=Path, default=Path("config/orderbook-stability-sim.example.yaml"))
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--refresh-seconds", type=float, default=None)
    parser.add_argument("--state-json", type=Path, default=None)
    parser.add_argument("--no-screen", action="store_true")
    args = parser.parse_args()
    run_simulator(args.config, args.iterations, args.refresh_seconds, args.state_json, args.no_screen)


if __name__ == "__main__":
    main()

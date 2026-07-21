#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from quantbot.strategy.orderbook_stability import OrderBookStabilityStrategy

try:
    from scripts.simulate_orderbook_stability_live import (
        BookSnapshot,
        RuntimeConfig,
        _decimal,
        _fetch_market_frame,
        _load_config,
    )
except ModuleNotFoundError:
    from simulate_orderbook_stability_live import (
        BookSnapshot,
        RuntimeConfig,
        _decimal,
        _fetch_market_frame,
        _load_config,
    )


@dataclass(frozen=True)
class FeeChaserConfig:
    fee_per_side_bps: Decimal = Decimal("10")
    extra_buy_discount_bps: Decimal = Decimal("10")
    net_profit_target_bps: Decimal = Decimal("10")
    reprice_threshold_bps: Decimal = Decimal("2")
    trail_giveback_bps: Decimal = Decimal("5")
    minimum_reprice_seconds: int = 10
    max_hold_minutes: int = 240

    @property
    def total_fee_bps(self) -> Decimal:
        return self.fee_per_side_bps * Decimal("2")

    @property
    def buy_discount_bps(self) -> Decimal:
        return self.total_fee_bps + self.extra_buy_discount_bps


@dataclass(frozen=True)
class ChaserRuntimeConfig:
    market: RuntimeConfig
    chaser: FeeChaserConfig


@dataclass
class PendingPaperBuy:
    symbol: str
    created_at: datetime
    last_repriced_at: datetime
    expires_at: datetime
    reference_price: Decimal
    limit_price: Decimal
    candidate_score: Decimal
    replacements: int = 0


@dataclass
class PaperPosition:
    symbol: str
    entry_time: datetime
    entry_price: Decimal
    entry_cash_usdt: Decimal
    entry_fee_usdt: Decimal
    qty: Decimal
    minimum_sell_price: Decimal
    peak_bid: Decimal
    trailing_floor: Decimal
    timeout_at: datetime
    trail_armed: bool = False
    sell_replacements: int = 0


@dataclass
class FeeChaserState:
    starting_cash_usdt: Decimal
    cash_usdt: Decimal
    pending_buy: PendingPaperBuy | None = None
    position: PaperPosition | None = None
    closed_trades: list[dict[str, Any]] = field(default_factory=list)
    phase: str = "scan"
    status: str = "starting"
    cancelled_buys: int = 0
    replaced_buys: int = 0
    last_error: str | None = None


def _load_chaser_config(path: Path) -> ChaserRuntimeConfig:
    market = _load_config(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    values = raw.get("fee_chaser") or {}
    chaser = FeeChaserConfig(
        fee_per_side_bps=_decimal(values.get("fee_per_side_bps"), Decimal("10")),
        extra_buy_discount_bps=_decimal(values.get("extra_buy_discount_bps"), Decimal("10")),
        net_profit_target_bps=_decimal(values.get("net_profit_target_bps"), Decimal("10")),
        reprice_threshold_bps=_decimal(values.get("reprice_threshold_bps"), Decimal("2")),
        trail_giveback_bps=_decimal(values.get("trail_giveback_bps"), Decimal("5")),
        minimum_reprice_seconds=int(values.get("minimum_reprice_seconds", 10)),
        max_hold_minutes=int(values.get("max_hold_minutes", 240)),
    )
    if chaser.fee_per_side_bps < 0 or chaser.extra_buy_discount_bps < 0:
        raise ValueError("fee and buy discount must be non-negative")
    if chaser.net_profit_target_bps <= 0:
        raise ValueError("net profit target must be positive")
    if chaser.trail_giveback_bps <= 0:
        raise ValueError("trail giveback must be positive")
    return ChaserRuntimeConfig(market=market, chaser=chaser)


def _fee_rate(config: FeeChaserConfig) -> Decimal:
    return config.fee_per_side_bps / Decimal("10000")


def _relative_distance_bps(left: Decimal, right: Decimal) -> Decimal:
    if right <= 0:
        return Decimal("99999")
    return abs(left / right - Decimal("1")) * Decimal("10000")


def _buy_limit_price(
    reference_price: Decimal,
    best_bid: Decimal,
    config: FeeChaserConfig,
) -> Decimal:
    discounted = reference_price * (Decimal("1") - config.buy_discount_bps / Decimal("10000"))
    return min(discounted, best_bid)


def _minimum_sell_price(
    entry_cash_usdt: Decimal,
    qty: Decimal,
    config: FeeChaserConfig,
) -> Decimal:
    if entry_cash_usdt <= 0 or qty <= 0:
        return Decimal("0")
    desired_cash = entry_cash_usdt * (
        Decimal("1") + config.net_profit_target_bps / Decimal("10000")
    )
    return desired_cash / (qty * (Decimal("1") - _fee_rate(config)))


def _net_liquidation_value(
    position: PaperPosition,
    bid_price: Decimal,
    config: FeeChaserConfig,
) -> Decimal:
    return position.qty * bid_price * (Decimal("1") - _fee_rate(config))


def _net_bps(entry_cash_usdt: Decimal, exit_cash_usdt: Decimal) -> Decimal:
    if entry_cash_usdt <= 0:
        return Decimal("0")
    return (exit_cash_usdt / entry_cash_usdt - Decimal("1")) * Decimal("10000")


def _selected_candidate(
    frame: pd.DataFrame,
    config: RuntimeConfig,
) -> tuple[pd.Series, Decimal] | None:
    selector = OrderBookStabilityStrategy(config.strategy, "MULTI")
    candidate = selector.select_pair(frame)
    if candidate is None:
        return None
    rows = frame[frame["symbol"] == candidate.symbol]
    if rows.empty:
        return None
    return rows.iloc[0], candidate.score


def _open_pending_buy(
    state: FeeChaserState,
    row: pd.Series,
    score: Decimal,
    snapshot: BookSnapshot,
    config: ChaserRuntimeConfig,
) -> None:
    reference = _decimal(row.get("_lob_stable_price"), snapshot.microprice)
    limit_price = _buy_limit_price(reference, snapshot.bid_price, config.chaser)
    if limit_price <= 0:
        state.phase = "scan"
        state.status = "NO_TRADE: invalid calculated buy limit"
        return
    state.pending_buy = PendingPaperBuy(
        symbol=snapshot.symbol,
        created_at=snapshot.timestamp,
        last_repriced_at=snapshot.timestamp,
        expires_at=snapshot.timestamp + timedelta(minutes=config.market.max_pending_minutes),
        reference_price=reference,
        limit_price=limit_price,
        candidate_score=score,
    )
    state.phase = "pending_buy"
    state.status = (
        f"paper buy {snapshot.symbol} at {limit_price}; "
        f"discount={config.chaser.buy_discount_bps}bps"
    )


def _fill_pending_buy(
    state: FeeChaserState,
    snapshot: BookSnapshot,
    config: ChaserRuntimeConfig,
) -> bool:
    pending = state.pending_buy
    if pending is None or snapshot.ask_price > pending.limit_price:
        return False
    fee_rate = _fee_rate(config.chaser)
    entry_cash = state.cash_usdt
    entry_fee = entry_cash * fee_rate
    invested_cash = entry_cash - entry_fee
    qty = invested_cash / pending.limit_price if pending.limit_price > 0 else Decimal("0")
    minimum_sell = _minimum_sell_price(entry_cash, qty, config.chaser)
    state.position = PaperPosition(
        symbol=pending.symbol,
        entry_time=snapshot.timestamp,
        entry_price=pending.limit_price,
        entry_cash_usdt=entry_cash,
        entry_fee_usdt=entry_fee,
        qty=qty,
        minimum_sell_price=minimum_sell,
        peak_bid=snapshot.bid_price,
        trailing_floor=minimum_sell,
        timeout_at=snapshot.timestamp + timedelta(minutes=config.chaser.max_hold_minutes),
    )
    state.cash_usdt = Decimal("0")
    state.pending_buy = None
    state.phase = "holding"
    state.status = f"paper buy filled {snapshot.symbol}; minimum net target {minimum_sell}"
    return True


def _cancel_pending(state: FeeChaserState, reason: str) -> None:
    if state.pending_buy is None:
        return
    state.cancelled_buys += 1
    state.pending_buy = None
    state.phase = "scan"
    state.status = f"paper buy cancelled: {reason}"


def _update_pending_buy(
    state: FeeChaserState,
    frame: pd.DataFrame,
    snapshots: dict[str, BookSnapshot],
    config: ChaserRuntimeConfig,
) -> None:
    pending = state.pending_buy
    if pending is None:
        return
    current_snapshot = snapshots.get(pending.symbol)
    if current_snapshot is None:
        _cancel_pending(state, f"missing {pending.symbol} book")
        return
    # A standing order gets its fill check before any cancel/replace decision.
    if _fill_pending_buy(state, current_snapshot, config):
        return
    if current_snapshot.timestamp >= pending.expires_at:
        _cancel_pending(state, "pending deadline elapsed")
        return
    selected = _selected_candidate(frame, config.market)
    if selected is None:
        _cancel_pending(state, "no eligible pair")
        return
    row, score = selected
    symbol = str(row["symbol"])
    selected_snapshot = snapshots.get(symbol)
    if selected_snapshot is None:
        _cancel_pending(state, f"missing selected {symbol} book")
        return
    reference = _decimal(row.get("_lob_stable_price"), selected_snapshot.microprice)
    desired_limit = _buy_limit_price(reference, selected_snapshot.bid_price, config.chaser)
    age = selected_snapshot.timestamp - pending.last_repriced_at
    changed_symbol = symbol != pending.symbol
    changed_price = (
        _relative_distance_bps(desired_limit, pending.limit_price)
        >= config.chaser.reprice_threshold_bps
    )
    if (changed_symbol or changed_price) and age >= timedelta(
        seconds=config.chaser.minimum_reprice_seconds
    ):
        state.cancelled_buys += 1
        state.replaced_buys += 1
        pending.symbol = symbol
        pending.reference_price = reference
        pending.limit_price = desired_limit
        pending.candidate_score = score
        pending.last_repriced_at = selected_snapshot.timestamp
        pending.replacements += 1
        state.status = (
            f"cancel/replace paper buy #{pending.replacements}: {symbol} at {desired_limit}"
        )
        return
    state.status = (
        f"standing paper buy {pending.symbol} at {pending.limit_price}; "
        f"ask={current_snapshot.ask_price}"
    )


def _close_position(
    state: FeeChaserState,
    snapshot: BookSnapshot,
    exit_price: Decimal,
    reason: str,
    config: ChaserRuntimeConfig,
) -> None:
    position = state.position
    if position is None:
        return
    gross_proceeds = position.qty * exit_price
    exit_fee = gross_proceeds * _fee_rate(config.chaser)
    exit_cash = gross_proceeds - exit_fee
    net = _net_bps(position.entry_cash_usdt, exit_cash)
    gross = (exit_price / position.entry_price - Decimal("1")) * Decimal("10000")
    state.cash_usdt = exit_cash
    state.closed_trades.append(
        {
            "symbol": position.symbol,
            "entry_time": position.entry_time.isoformat(),
            "exit_time": snapshot.timestamp.isoformat(),
            "entry_price": str(position.entry_price),
            "exit_price": str(exit_price),
            "gross_bps": str(gross),
            "net_bps": str(net),
            "entry_fee_usdt": str(position.entry_fee_usdt),
            "exit_fee_usdt": str(exit_fee),
            "total_fee_usdt": str(position.entry_fee_usdt + exit_fee),
            "reason": reason,
            "is_win": net > 0,
        }
    )
    state.position = None
    state.phase = "scan"
    state.status = f"closed {position.symbol}: {reason}; net={net:.2f}bps"


def _update_position(
    state: FeeChaserState,
    snapshots: dict[str, BookSnapshot],
    config: ChaserRuntimeConfig,
) -> None:
    position = state.position
    if position is None:
        return
    snapshot = snapshots.get(position.symbol)
    if snapshot is None:
        state.status = f"holding {position.symbol}; missing book"
        return
    if snapshot.timestamp >= position.timeout_at:
        _close_position(state, snapshot, snapshot.bid_price, "timeout_at_bid", config)
        return
    previous_peak = position.peak_bid
    if snapshot.bid_price > position.peak_bid:
        position.peak_bid = snapshot.bid_price
    if position.peak_bid >= position.minimum_sell_price:
        position.trail_armed = True
        new_floor = max(
            position.minimum_sell_price,
            position.peak_bid
            * (Decimal("1") - config.chaser.trail_giveback_bps / Decimal("10000")),
        )
        if (
            new_floor > position.trailing_floor
            and _relative_distance_bps(new_floor, position.trailing_floor)
            >= config.chaser.reprice_threshold_bps
        ):
            position.trailing_floor = new_floor
            position.sell_replacements += 1
    if (
        position.trail_armed
        and snapshot.bid_price < previous_peak
        and snapshot.bid_price <= position.trailing_floor
    ):
        _close_position(
            state,
            snapshot,
            snapshot.bid_price,
            "trailing_peak_exit_at_bid",
            config,
        )
        return
    liquidation = _net_liquidation_value(position, snapshot.bid_price, config.chaser)
    current_net = _net_bps(position.entry_cash_usdt, liquidation)
    state.phase = "trailing_sell" if position.trail_armed else "holding"
    state.status = (
        f"{state.phase} {position.symbol}; net={current_net:.2f}bps "
        f"peak={position.peak_bid} floor={position.trailing_floor}"
    )


def _scan_for_buy(
    state: FeeChaserState,
    frame: pd.DataFrame,
    snapshots: dict[str, BookSnapshot],
    config: ChaserRuntimeConfig,
) -> None:
    selected = _selected_candidate(frame, config.market)
    if selected is None:
        state.phase = "scan"
        state.status = "NO_TRADE: no eligible current order-book candidate"
        return
    row, score = selected
    snapshot = snapshots.get(str(row["symbol"]))
    if snapshot is None:
        state.status = "NO_TRADE: selected book missing"
        return
    _open_pending_buy(state, row, score, snapshot, config)


def _equity(
    state: FeeChaserState,
    snapshots: dict[str, BookSnapshot],
    config: ChaserRuntimeConfig,
) -> tuple[Decimal, Decimal]:
    if state.position is None:
        equity = state.cash_usdt
    else:
        snapshot = snapshots.get(state.position.symbol)
        equity = (
            state.position.entry_cash_usdt
            if snapshot is None
            else _net_liquidation_value(state.position, snapshot.bid_price, config.chaser)
        )
    total = _net_bps(state.starting_cash_usdt, equity)
    return equity, total


def _render(
    state: FeeChaserState,
    frame: pd.DataFrame | None,
    snapshots: dict[str, BookSnapshot],
    config: ChaserRuntimeConfig,
    started_at: datetime,
) -> Group:
    equity, total_bps = _equity(state, snapshots, config)
    header = Table.grid(expand=True)
    header.add_column()
    header.add_column(justify="right")
    header.add_row("Mode", "[bold yellow]FEE CHASER PAPER SIM - NO EXCHANGE ORDERS[/]")
    header.add_row("Started", started_at.strftime("%Y-%m-%d %H:%M:%S UTC"))
    header.add_row("Updated", datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"))
    header.add_row("Phase", state.phase)
    header.add_row("Status", state.status)
    header.add_row(
        "Pricing",
        f"buy -{config.chaser.buy_discount_bps}bps; "
        f"target +{config.chaser.net_profit_target_bps} net bps; "
        f"trail {config.chaser.trail_giveback_bps}bps",
    )
    if state.last_error:
        header.add_row("Last error", f"[red]{state.last_error}[/]")

    account = Table(title="Paper Account", expand=True)
    for column in (
        "Start",
        "Equity",
        "Net bps",
        "Cash",
        "Trades",
        "Buy cancels",
        "Buy replaces",
    ):
        account.add_column(column, justify="right")
    account.add_row(
        f"{state.starting_cash_usdt:.2f}",
        f"{equity:.2f}",
        f"[{'green' if total_bps >= 0 else 'red'}]{total_bps:.2f}[/]",
        f"{state.cash_usdt:.2f}",
        str(len(state.closed_trades)),
        str(state.cancelled_buys),
        str(state.replaced_buys),
    )

    order = Table(title="Current Simulated Order / Position", expand=True)
    for column in ("Kind", "Symbol", "Price", "Target/Floor", "Peak", "Replaces", "Deadline"):
        order.add_column(column, justify="right")
    if state.pending_buy is not None:
        pending = state.pending_buy
        order.add_row(
            "passive buy",
            pending.symbol,
            f"{pending.limit_price:.10g}",
            "-",
            "-",
            str(pending.replacements),
            pending.expires_at.strftime("%H:%M:%S"),
        )
    elif state.position is not None:
        position = state.position
        order.add_row(
            "trailing sell" if position.trail_armed else "holding",
            position.symbol,
            f"{position.entry_price:.10g}",
            f"{position.minimum_sell_price:.10g}/{position.trailing_floor:.10g}",
            f"{position.peak_bid:.10g}",
            str(position.sell_replacements),
            position.timeout_at.strftime("%H:%M:%S"),
        )
    else:
        order.add_row("scan", "-", "-", "-", "-", "-", "-")

    candidates = Table(title="Current Public-Depth Ranking", expand=True)
    for column in ("Rank", "Symbol", "Bid", "Ask", "Spread", "Score", "State"):
        candidates.add_column(column, justify="right")
    if frame is not None and not frame.empty:
        selector = OrderBookStabilityStrategy(config.market.strategy, "MULTI")
        for rank, candidate in enumerate(selector.rank_pairs(frame)[:10], start=1):
            row = frame[frame["symbol"] == candidate.symbol].iloc[0]
            candidates.add_row(
                str(rank),
                candidate.symbol,
                f"{_decimal(row.get('bid_price')):.10g}",
                f"{_decimal(row.get('ask_price')):.10g}",
                f"{_decimal(row.get('relative_spread_bps')):.2f}",
                f"{candidate.score:.3f}",
                "eligible" if candidate.eligible else ",".join(candidate.reasons[:2]),
            )
    else:
        candidates.add_row("-", "-", "-", "-", "-", "-", "waiting")

    trades = Table(title="Recent Closed Paper Trades", expand=True)
    for column in ("#", "Symbol", "Reason", "Entry", "Exit", "Gross", "Net"):
        trades.add_column(column, justify="right")
    if state.closed_trades:
        for index, trade in enumerate(state.closed_trades[-6:], start=1):
            color = "green" if trade["is_win"] else "red"
            trades.add_row(
                str(index),
                str(trade["symbol"]),
                str(trade["reason"]),
                str(trade["entry_price"]),
                str(trade["exit_price"]),
                f"{_decimal(trade['gross_bps']):.2f}",
                f"[{color}]{_decimal(trade['net_bps']):.2f}[/]",
            )
    else:
        trades.add_row("-", "-", "-", "-", "-", "-", "-")

    warning = Panel(
        Text(
            "Paper-only public-depth simulation. Causal ranking and trailing peaks cannot know "
            "the future best price. Queue position, partial fills, latency, and tick filters are "
            "not modeled. No exchange order or cancellation is submitted.",
            style="yellow",
        ),
        title="Safety",
        border_style="yellow",
    )
    return Group(
        Panel(header, title="Quantbot Dynamic Order-Book Fee Chaser", border_style="magenta"),
        account,
        order,
        candidates,
        trades,
        warning,
    )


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


def _write_state(
    path: Path,
    state: FeeChaserState,
    frame: pd.DataFrame | None,
    snapshots: dict[str, BookSnapshot],
    config: ChaserRuntimeConfig,
    started_at: datetime,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "orderbook_fee_chaser_paper_sim",
        "paper_only": True,
        "exchange_orders": "disabled",
        "started_at": started_at,
        "updated_at": datetime.now(UTC),
        "fee_chaser": asdict(config.chaser),
        "state": asdict(state),
        "top_candidates": [] if frame is None else frame.head(10).to_dict(orient="records"),
        "snapshots": {symbol: asdict(snapshot) for symbol, snapshot in snapshots.items()},
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_jsonify),
        encoding="utf-8",
    )
    temporary.replace(path)


def run_simulator(
    config_path: Path,
    iterations: int | None,
    refresh_seconds: float | None,
    state_json: Path | None,
    no_screen: bool,
) -> None:
    config = _load_chaser_config(config_path)
    if refresh_seconds is not None:
        config.market.refresh_seconds = refresh_seconds
    state = FeeChaserState(
        starting_cash_usdt=config.market.starting_cash_usdt,
        cash_usdt=config.market.starting_cash_usdt,
    )
    histories: dict[str, deque[Decimal]] = {}
    snapshots: dict[str, BookSnapshot] = {}
    frame: pd.DataFrame | None = None
    session = requests.Session()
    started_at = datetime.now(UTC)

    def tick() -> None:
        nonlocal frame, snapshots
        frame, snapshots = _fetch_market_frame(session, config.market, histories)
        if state.position is not None:
            _update_position(state, snapshots, config)
        elif state.pending_buy is not None:
            _update_pending_buy(state, frame, snapshots, config)
        else:
            _scan_for_buy(state, frame, snapshots, config)
        state.last_error = None

    def persist() -> None:
        if state_json is not None:
            _write_state(state_json, state, frame, snapshots, config, started_at)

    if no_screen:
        loop = 0
        while iterations is None or loop < iterations:
            try:
                tick()
            except Exception as exc:  # noqa: BLE001 - keep a paper monitor alive.
                state.last_error = str(exc)
                state.status = "error; retrying"
            persist()
            loop += 1
            if iterations is not None and loop >= iterations:
                break
            time.sleep(config.market.refresh_seconds)
        return

    with Live(
        _render(state, frame, snapshots, config, started_at),
        refresh_per_second=4,
        screen=True,
    ) as live:
        loop = 0
        while iterations is None or loop < iterations:
            try:
                tick()
            except Exception as exc:  # noqa: BLE001 - keep a paper monitor alive.
                state.last_error = str(exc)
                state.status = "error; retrying"
            persist()
            live.update(_render(state, frame, snapshots, config, started_at))
            loop += 1
            if iterations is not None and loop >= iterations:
                break
            time.sleep(config.market.refresh_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dynamic fee-aware public order-book paper simulator."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/orderbook-fee-chaser-sim.example.yaml"),
    )
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--refresh-seconds", type=float, default=None)
    parser.add_argument(
        "--state-json",
        type=Path,
        default=Path("labs/runtime/orderbook-fee-chaser-state.json"),
    )
    parser.add_argument("--no-screen", action="store_true")
    args = parser.parse_args()
    run_simulator(
        args.config,
        args.iterations,
        args.refresh_seconds,
        args.state_json,
        args.no_screen,
    )


if __name__ == "__main__":
    main()

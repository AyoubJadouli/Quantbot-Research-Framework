from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quantbot.research.four_hour_extrema import (
    MAX_EVENT_SPAN,
    PAIR_COUNT,
    CausalExtremaFeatures,
    MinuteBars,
)

Float64Array = NDArray[np.float64]


@dataclass(frozen=True)
class PaperPredictions:
    entry_probability: Float64Array
    exit_probability: Float64Array
    q10_net_bps: Float64Array

    def validate(self, row_count: int) -> None:
        shape = (row_count, PAIR_COUNT)
        for name in ("entry_probability", "exit_probability", "q10_net_bps"):
            values = np.asarray(getattr(self, name))
            if values.shape != shape or not bool(np.isfinite(values).all()):
                raise ValueError(f"{name} must be finite with shape {shape}")
        for name in ("entry_probability", "exit_probability"):
            values = np.asarray(getattr(self, name))
            if bool(np.any((values < 0.0) | (values > 1.0))):
                raise ValueError(f"{name} must remain in [0, 1]")


@dataclass(frozen=True)
class BacktestThresholds:
    entry_probability: float
    exit_probability: float
    q10_net_bps: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.entry_probability <= 1.0:
            raise ValueError("entry_probability must be in [0, 1]")
        if not 0.0 <= self.exit_probability <= 1.0:
            raise ValueError("exit_probability must be in [0, 1]")
        if not np.isfinite(self.q10_net_bps):
            raise ValueError("q10_net_bps must be finite")


@dataclass(frozen=True)
class PaperTrade:
    pair_index: int
    symbol: str
    anchor_index: int
    signal_index: int
    entry_index: int
    exit_signal_index: int
    exit_index: int
    entry_price: float
    exit_price: float
    exit_reason: str
    event_age_minutes: int
    holding_minutes: int
    predicted_entry_probability: float
    predicted_q10_net_bps: float
    predicted_exit_probability: float


@dataclass(frozen=True)
class CostScenarioSummary:
    round_trip_cost_bps: float
    starting_equity: float
    ending_equity: float
    compounded_return_bps: float
    sum_trade_net_bps: float
    maximum_drawdown_bps: float
    trade_count: int
    wins: int
    losses: int
    win_rate: float
    maximum_pair_trade_share: float
    average_holding_minutes: float
    exposure_fraction: float
    fees_paid: float


@dataclass(frozen=True)
class ScenarioReplay:
    summary: CostScenarioSummary
    trade_net_bps: Float64Array
    equity_timestamps_ns: NDArray[np.int64]
    equity: Float64Array


@dataclass(frozen=True)
class PaperBacktestResult:
    thresholds: BacktestThresholds
    decision_start_index: int
    entry_anchor_stop_index: int
    decision_stop_index: int
    trades: tuple[PaperTrade, ...]
    scenarios: dict[float, ScenarioReplay]


def _net_factor(
    price_ratio: float | Float64Array, round_trip_cost_bps: float
) -> float | Float64Array:
    one_way = round_trip_cost_bps / 2.0 / 10_000.0
    return np.asarray(price_ratio) * (1.0 - one_way) ** 2 - 1.0


def _net_at_close_bps(close: float, entry: float, cost_bps: float = 31.0) -> float:
    return float(_net_factor(close / entry, cost_bps) * 10_000.0)


def _choose_entry_pair(
    candidates: NDArray[np.int64],
    predictions: PaperPredictions,
    decision: int,
) -> int:
    ordered = sorted(
        (int(pair) for pair in candidates),
        key=lambda pair: (
            -float(predictions.q10_net_bps[decision, pair]),
            pair,
        ),
    )
    return ordered[0]


def _generate_trades(
    bars: MinuteBars,
    features: CausalExtremaFeatures,
    predictions: PaperPredictions,
    thresholds: BacktestThresholds,
    *,
    decision_start_index: int,
    entry_anchor_stop_index: int,
    decision_stop_index: int,
) -> tuple[PaperTrade, ...]:
    rows = len(bars.timestamps_ns)
    if features.valid.shape != (rows, PAIR_COUNT):
        raise ValueError("causal features do not match bars")
    predictions.validate(rows)
    if not (
        0 <= decision_start_index < entry_anchor_stop_index < decision_stop_index <= rows
    ):
        raise ValueError("invalid backtest index boundaries")
    if entry_anchor_stop_index + MAX_EVENT_SPAN > decision_stop_index:
        raise ValueError("entry-anchor cutoff does not preserve the 240-minute event horizon")

    trades: list[PaperTrade] = []
    position_pair: int | None = None
    anchor_index = -1
    entry_signal = -1
    entry_index = -1
    entry_price = 0.0
    predicted_entry_probability = 0.0
    predicted_q10 = 0.0
    high_water_gross_bps = -np.inf

    for decision in range(decision_start_index, decision_stop_index - 1):
        if position_pair is None:
            latest_low = np.asarray(features.latest_low_index[decision], dtype=np.int64)
            low_age = np.asarray(features.minutes_since_low[decision], dtype=np.int64)
            eligible = (
                np.asarray(features.range_gate[decision], dtype=bool)
                & (low_age >= 0)
                & (low_age <= 2)
                & (latest_low >= decision_start_index)
                & (latest_low < entry_anchor_stop_index)
                & (
                    np.asarray(predictions.entry_probability[decision])
                    >= thresholds.entry_probability
                )
                & (np.asarray(predictions.q10_net_bps[decision]) >= thresholds.q10_net_bps)
            )
            candidates = np.flatnonzero(eligible)
            if len(candidates) == 0:
                continue
            pair = _choose_entry_pair(candidates, predictions, decision)
            position_pair = pair
            anchor_index = int(latest_low[pair])
            entry_signal = decision
            entry_index = decision + 1
            entry_price = float(bars.opens[entry_index, pair])
            predicted_entry_probability = float(
                predictions.entry_probability[decision, pair]
            )
            predicted_q10 = float(predictions.q10_net_bps[decision, pair])
            high_water_gross_bps = 0.0
            continue

        pair = position_pair
        close = float(bars.closes[decision, pair])
        gross_close_bps = (close / entry_price - 1.0) * 10_000.0
        high_water_gross_bps = max(high_water_gross_bps, gross_close_bps)
        current_net31_bps = _net_at_close_bps(close, entry_price, 31.0)
        high_water_net31_bps = float(
            _net_factor(1.0 + high_water_gross_bps / 10_000.0, 31.0) * 10_000.0
        )
        next_index = decision + 1
        reason: str | None = None
        if gross_close_bps <= -80.0:
            reason = "completed_close_stop"
        elif next_index >= anchor_index + MAX_EVENT_SPAN:
            reason = "event_timeout"
        elif (
            0 <= features.minutes_since_high[decision, pair] <= 2
            and predictions.exit_probability[decision, pair] >= thresholds.exit_probability
            and current_net31_bps > 0.0
        ):
            reason = "model_post_high"
        elif (
            high_water_net31_bps > 0.0
            and high_water_gross_bps - gross_close_bps >= 40.0
            and current_net31_bps > 0.0
        ):
            reason = "profitable_giveback"
        elif next_index == decision_stop_index and decision_stop_index < rows:
            reason = "monthly_terminal"

        if reason is None:
            continue
        exit_price = float(bars.opens[next_index, pair])
        trades.append(
            PaperTrade(
                pair_index=pair,
                symbol=bars.symbols[pair],
                anchor_index=anchor_index,
                signal_index=entry_signal,
                entry_index=entry_index,
                exit_signal_index=decision,
                exit_index=next_index,
                entry_price=entry_price,
                exit_price=exit_price,
                exit_reason=reason,
                event_age_minutes=next_index - anchor_index,
                holding_minutes=next_index - entry_index,
                predicted_entry_probability=predicted_entry_probability,
                predicted_q10_net_bps=predicted_q10,
                predicted_exit_probability=float(predictions.exit_probability[decision, pair]),
            )
        )
        position_pair = None

    if position_pair is not None:
        raise RuntimeError("entry embargo failed to leave the monthly paper portfolio flat")
    return tuple(trades)


def _replay_cost(
    bars: MinuteBars,
    trades: tuple[PaperTrade, ...],
    *,
    start: int,
    stop: int,
    round_trip_cost_bps: float,
    starting_equity: float,
) -> ScenarioReplay:
    if (
        not np.isfinite(round_trip_cost_bps)
        or not 0.0 <= round_trip_cost_bps < 20_000.0
        or not np.isfinite(starting_equity)
        or starting_equity <= 0.0
    ):
        raise ValueError("cost and starting equity must be finite with valid signs")
    one_way = round_trip_cost_bps / 2.0 / 10_000.0
    equity = float(starting_equity)
    fees_paid = 0.0
    trade_net: list[float] = []
    pair_counts = np.zeros(PAIR_COUNT, dtype=np.int64)
    holdings = 0
    curve = np.full(stop - start, np.nan, dtype=np.float64)
    cursor = start
    for trade in trades:
        if trade.entry_index < cursor or trade.exit_index >= stop:
            raise ValueError("trade path is overlapping or outside the replay interval")
        curve[cursor - start : trade.entry_index - start] = equity
        entry_fee = equity * one_way
        fees_paid += entry_fee
        invested = equity - entry_fee
        units = invested / trade.entry_price
        for index in range(trade.entry_index, trade.exit_index):
            # Mark the open position at liquidatable value. Reserving the
            # scenario exit fee keeps stressed drawdown fee-inclusive even
            # before the eventual exit fill.
            curve[index - start] = (
                units * float(bars.closes[index, trade.pair_index]) * (1.0 - one_way)
            )
        gross_exit_value = units * trade.exit_price
        exit_fee = gross_exit_value * one_way
        fees_paid += exit_fee
        equity = gross_exit_value - exit_fee
        curve[trade.exit_index - start] = equity
        cursor = trade.exit_index + 1
        net_bps = float(
            _net_factor(trade.exit_price / trade.entry_price, round_trip_cost_bps)
            * 10_000.0
        )
        trade_net.append(net_bps)
        pair_counts[trade.pair_index] += 1
        holdings += trade.holding_minutes
    curve[cursor - start :] = equity
    if not bool(np.isfinite(curve).all()):
        raise RuntimeError("equity replay left non-finite rows")
    peak = np.maximum.accumulate(np.concatenate(([starting_equity], curve)))[1:]
    drawdown = (curve / peak - 1.0) * 10_000.0
    net_values = np.asarray(trade_net, dtype=np.float64)
    trade_count = len(trades)
    wins = int((net_values > 0.0).sum())
    losses = trade_count - wins
    maximum_pair_share = (
        float(pair_counts.max() / trade_count) if trade_count else 0.0
    )
    summary = CostScenarioSummary(
        round_trip_cost_bps=float(round_trip_cost_bps),
        starting_equity=float(starting_equity),
        ending_equity=equity,
        compounded_return_bps=(equity / starting_equity - 1.0) * 10_000.0,
        sum_trade_net_bps=float(net_values.sum()),
        maximum_drawdown_bps=float(-drawdown.min()) if len(drawdown) else 0.0,
        trade_count=trade_count,
        wins=wins,
        losses=losses,
        win_rate=float(wins / trade_count) if trade_count else 0.0,
        maximum_pair_trade_share=maximum_pair_share,
        average_holding_minutes=float(holdings / trade_count) if trade_count else 0.0,
        exposure_fraction=float(holdings / max(stop - start, 1)),
        fees_paid=fees_paid,
    )
    return ScenarioReplay(
        summary=summary,
        trade_net_bps=net_values,
        equity_timestamps_ns=np.asarray(bars.timestamps_ns[start:stop], dtype=np.int64),
        equity=curve,
    )


def replay_fixed_trades(
    bars: MinuteBars,
    trades: Sequence[PaperTrade],
    *,
    start_index: int,
    stop_index: int,
    cost_scenarios_bps: Sequence[float] = (21.0, 31.0, 51.0),
    starting_equity: float = 100.0,
) -> dict[float, ScenarioReplay]:
    """Replay one immutable, non-overlapping paper trade path at fixed costs."""

    rows = len(bars.timestamps_ns)
    if not 0 <= start_index < stop_index <= rows:
        raise ValueError("fixed-trade replay indices are invalid")
    costs = tuple(float(value) for value in cost_scenarios_bps)
    if (
        not costs
        or len(set(costs)) != len(costs)
        or any(not np.isfinite(cost) or not 0.0 <= cost < 20_000.0 for cost in costs)
    ):
        raise ValueError("cost scenarios must be finite, nonnegative, and unique")
    if not np.isfinite(starting_equity) or starting_equity <= 0.0:
        raise ValueError("starting_equity must be finite and positive")
    fixed_trades = tuple(trades)
    return {
        cost: _replay_cost(
            bars,
            fixed_trades,
            start=start_index,
            stop=stop_index,
            round_trip_cost_bps=cost,
            starting_equity=starting_equity,
        )
        for cost in costs
    }


def run_one_slot_backtest(
    bars: MinuteBars,
    features: CausalExtremaFeatures,
    predictions: PaperPredictions,
    thresholds: BacktestThresholds,
    *,
    decision_start_index: int,
    entry_anchor_stop_index: int,
    decision_stop_index: int,
    cost_scenarios_bps: Sequence[float] = (21.0, 31.0, 51.0),
    starting_equity: float = 100.0,
) -> PaperBacktestResult:
    trades = _generate_trades(
        bars,
        features,
        predictions,
        thresholds,
        decision_start_index=decision_start_index,
        entry_anchor_stop_index=entry_anchor_stop_index,
        decision_stop_index=decision_stop_index,
    )
    scenarios = replay_fixed_trades(
        bars,
        trades,
        start_index=decision_start_index,
        stop_index=decision_stop_index,
        cost_scenarios_bps=cost_scenarios_bps,
        starting_equity=starting_equity,
    )
    return PaperBacktestResult(
        thresholds=thresholds,
        decision_start_index=decision_start_index,
        entry_anchor_stop_index=entry_anchor_stop_index,
        decision_stop_index=decision_stop_index,
        trades=trades,
        scenarios=scenarios,
    )


__all__ = [
    "BacktestThresholds",
    "CostScenarioSummary",
    "PaperBacktestResult",
    "PaperPredictions",
    "PaperTrade",
    "ScenarioReplay",
    "replay_fixed_trades",
    "run_one_slot_backtest",
]

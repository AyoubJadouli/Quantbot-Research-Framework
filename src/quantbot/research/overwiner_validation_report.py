from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quantbot.ml.overwiner import ONE_MINUTE_NS


@dataclass(frozen=True)
class ValidationOracleTrade:
    signal_index: int
    exit_index: int
    signal_time_ns: int
    entry_time_ns: int
    exit_time_ns: int
    symbol_id: int
    symbol: str
    holding_minutes: int
    net_bps: float
    log_equity_after: float


@dataclass(frozen=True)
class ValidationOracleResult:
    trades: tuple[ValidationOracleTrade, ...]
    starting_cash: float
    total_log_return: float
    sum_net_bps: float
    exposure_fraction: float

    @property
    def wins(self) -> int:
        return sum(trade.net_bps > 0.0 for trade in self.trades)

    @property
    def final_cash(self) -> float:
        exponent = np.log(self.starting_cash) + self.total_log_return
        if exponent > np.log(np.finfo(np.float64).max) - 2.0:
            return float("inf")
        return float(np.exp(exponent))

    @property
    def final_log10_cash(self) -> float:
        return float(
            (np.log(self.starting_cash) + self.total_log_return) / np.log(10.0)
        )

    @property
    def compounded_return_bps(self) -> float:
        if self.total_log_return > np.log(np.finfo(np.float64).max) - 2.0:
            return float("inf")
        return float(np.expm1(self.total_log_return) * 10_000.0)


def optimize_validation_oracle(
    timestamps_ns: np.ndarray,
    best_net_by_exit_minute: np.ndarray,
    best_pair_by_exit_minute: np.ndarray,
    symbols: tuple[str, ...],
    *,
    starting_cash: float = 100.0,
    minimum_net_bps: float = 0.0,
) -> ValidationOracleResult:
    """Optimize a future-aware non-overlapping path inside one bounded window.

    The caller must slice the target arrays to the desired comparison interval. Available
    holding periods are shortened near the end, ensuring no selected exit crosses the window.
    This is an unattainable hindsight ceiling, not a causal strategy.
    """

    timestamps = np.asarray(timestamps_ns)
    net_targets = np.asarray(best_net_by_exit_minute)
    pair_targets = np.asarray(best_pair_by_exit_minute)
    if timestamps.ndim != 1 or timestamps.dtype != np.dtype("int64"):
        raise ValueError("timestamps must be one-dimensional int64 nanoseconds")
    if len(timestamps) < 2 or bool(np.any(np.diff(timestamps) != ONE_MINUTE_NS)):
        raise ValueError("oracle window must be a contiguous one-minute interval")
    if net_targets.ndim != 2 or net_targets.shape[0] != len(timestamps):
        raise ValueError("net targets must have shape [time, holding horizon]")
    if pair_targets.shape != net_targets.shape:
        raise ValueError("pair targets must align with net targets")
    if not symbols:
        raise ValueError("symbols cannot be empty")
    if not np.isfinite(starting_cash) or starting_cash <= 0.0:
        raise ValueError("starting_cash must be positive and finite")
    if not np.isfinite(minimum_net_bps):
        raise ValueError("minimum_net_bps must be finite")

    row_count, maximum_horizon = net_targets.shape
    future_value = np.zeros(row_count + 1, dtype=np.float64)
    action_pair = np.full(row_count, -1, dtype=np.int16)
    action_holding = np.zeros(row_count, dtype=np.int16)
    holding_minutes = np.arange(1, maximum_horizon + 1, dtype=np.int64)
    for decision in range(row_count - 2, -1, -1):
        available_horizons = min(maximum_horizon, row_count - 1 - decision)
        no_trade = future_value[decision + 1]
        net = np.asarray(
            net_targets[decision, :available_horizons], dtype=np.float64
        )
        factors = 1.0 + net / 10_000.0
        future_indices = decision + holding_minutes[:available_horizons]
        candidates = np.where(
            np.isfinite(net) & (net > minimum_net_bps) & (factors > 0.0),
            np.log(factors) + future_value[future_indices],
            -np.inf,
        )
        best_offset = int(np.argmax(candidates))
        best_value = float(candidates[best_offset])
        if best_value > no_trade + 1e-12:
            pair = int(pair_targets[decision, best_offset])
            if not 0 <= pair < len(symbols):
                raise ValueError("oracle target contains an invalid pair id")
            action_pair[decision] = pair
            action_holding[decision] = best_offset + 1
            future_value[decision] = best_value
        else:
            future_value[decision] = no_trade

    trades: list[ValidationOracleTrade] = []
    log_equity = float(np.log(starting_cash))
    sum_net_bps = 0.0
    occupied_minutes = 0
    decision = 0
    while decision < row_count - 1:
        pair = int(action_pair[decision])
        hold = int(action_holding[decision])
        if pair < 0 or hold <= 0:
            decision += 1
            continue
        exit_index = decision + hold
        if exit_index >= row_count:
            raise RuntimeError("oracle action crosses the bounded validation window")
        net_bps = float(net_targets[decision, hold - 1])
        factor = 1.0 + net_bps / 10_000.0
        if not np.isfinite(factor) or factor <= 0.0:
            raise RuntimeError("oracle selected an invalid equity factor")
        log_equity += float(np.log(factor))
        sum_net_bps += net_bps
        occupied_minutes += hold
        trades.append(
            ValidationOracleTrade(
                signal_index=decision,
                exit_index=exit_index,
                signal_time_ns=int(timestamps[decision]),
                entry_time_ns=int(timestamps[decision] + ONE_MINUTE_NS),
                exit_time_ns=int(timestamps[exit_index]),
                symbol_id=pair,
                symbol=symbols[pair],
                holding_minutes=hold,
                net_bps=net_bps,
                log_equity_after=log_equity,
            )
        )
        decision = exit_index

    for previous, current in zip(trades[:-1], trades[1:], strict=True):
        if current.entry_time_ns <= previous.exit_time_ns:
            raise RuntimeError("oracle produced overlapping trades")
    observed_minutes = max(1, row_count - 1)
    return ValidationOracleResult(
        trades=tuple(trades),
        starting_cash=starting_cash,
        total_log_return=log_equity - float(np.log(starting_cash)),
        sum_net_bps=sum_net_bps,
        exposure_fraction=min(1.0, occupied_minutes / observed_minutes),
    )


__all__ = [
    "ValidationOracleResult",
    "ValidationOracleTrade",
    "optimize_validation_oracle",
]

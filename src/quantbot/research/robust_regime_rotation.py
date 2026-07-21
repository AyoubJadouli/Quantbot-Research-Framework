"""Causal, concentration-bounded monthly regime-rotation research.

This module consumes an already validated daily panel, emits target-weight research
rows, and delegates accounting to the audited daily portfolio replay.  It has no
exchange client, broker, credential, or order-submission path.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbot.research.published_strategy_comparison import (
    ComparisonResults,
    DailyPanel,
    StrategyWeights,
    run_cost_scenarios,
    write_artifacts,
)

STRATEGY_IDS = (
    "guard12_baseline",
    "guard12_cap2",
    "fixed60_top1",
    "equal_weight_hold",
    "no_trade",
)


@dataclass(frozen=True, order=True, slots=True)
class PolicyParameters:
    """One member of the frozen guarded-rotation family."""

    formation_days: int
    top_k: int
    market_threshold_bps: float
    min_selected_formation_bps: float


@dataclass(frozen=True, slots=True)
class GuardedRotationSpec:
    """Frozen research parameters, independent from evaluated outcomes."""

    formation_days_values: tuple[int, ...] = (30, 45, 60, 90, 120)
    top_k_values: tuple[int, ...] = (1, 2, 3)
    market_threshold_bps_values: tuple[float, ...] = (-500.0, 0.0, 500.0, 1000.0)
    min_selected_formation_bps_values: tuple[float, ...] = (0.0, 500.0, 1000.0, 2000.0)
    calibration_windows: int = 12
    required_history_days: int = 365
    min_calibration_trades: int = 3
    selection_round_trip_cost_bps: float = 20.0
    max_drawdown_weight: float = 0.2
    loss_penalty_bps: float = 150.0
    low_trade_penalty_bps: float = 250.0
    concentration_limit: float = 0.45
    concentration_penalty_bps: float = 1500.0
    simple_complexity_penalty_bps: float = 0.0
    generalized_complexity_penalty_bps: float = 300.0
    topk_risk_complexity_penalty_bps: float = 100.0
    challenger_pair_weight: float = 0.5
    bootstrap_seed: int = 20260705
    bootstrap_samples: int = 5000
    bootstrap_block_months: int = 4

    def __post_init__(self) -> None:
        if not self.formation_days_values or min(self.formation_days_values) <= 0:
            raise ValueError("formation days must be positive")
        if tuple(sorted(set(self.formation_days_values))) != self.formation_days_values:
            raise ValueError("formation days must be unique and increasing")
        if not self.top_k_values or min(self.top_k_values) <= 0:
            raise ValueError("top-k values must be positive")
        if tuple(sorted(set(self.top_k_values))) != self.top_k_values:
            raise ValueError("top-k values must be unique and increasing")
        if self.calibration_windows <= 0 or self.required_history_days <= 0:
            raise ValueError("history windows must be positive")
        if self.min_calibration_trades < 0:
            raise ValueError("minimum calibration trades cannot be negative")
        if self.selection_round_trip_cost_bps < 0.0:
            raise ValueError("selection cost cannot be negative")
        if not 0.0 <= self.concentration_limit <= 1.0:
            raise ValueError("concentration limit must be in [0, 1]")
        if not 0.0 < self.challenger_pair_weight <= 0.5:
            raise ValueError("challenger pair weight must be in (0, 0.5]")
        if self.bootstrap_samples <= 0 or self.bootstrap_block_months <= 0:
            raise ValueError("bootstrap settings must be positive")


@dataclass(frozen=True, slots=True)
class _MonthlySnapshot:
    execution_index: int
    signal_index: int
    next_execution_index: int
    eligible: np.ndarray
    returns_by_horizon: Mapping[int, np.ndarray]
    known_hold_returns: np.ndarray


@dataclass(frozen=True, slots=True)
class RotationBuildResult:
    """Frozen target weights plus decision-level audit tables."""

    strategies: Mapping[str, StrategyWeights]
    candidate_months: pd.DataFrame
    policy_grid_size: int


def _utc_day(value: str | pd.Timestamp, *, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    if timestamp != timestamp.normalize():
        raise ValueError(f"{name} must be a UTC day open")
    return timestamp


def _timestamp_location(panel: DailyPanel, timestamp: pd.Timestamp, *, name: str) -> int:
    locations = np.flatnonzero(panel.timestamps == timestamp)
    if len(locations) != 1:
        raise ValueError(f"panel must contain exactly one {name}: {timestamp}")
    return int(locations[0])


def _month_open_indices(panel: DailyPanel) -> list[int]:
    return [index for index, timestamp in enumerate(panel.timestamps) if timestamp.day == 1]


def _policy_grid(spec: GuardedRotationSpec) -> tuple[PolicyParameters, ...]:
    return tuple(
        PolicyParameters(formation_days, top_k, market_threshold, min_selected)
        for formation_days in spec.formation_days_values
        for top_k in spec.top_k_values
        for market_threshold in spec.market_threshold_bps_values
        for min_selected in spec.min_selected_formation_bps_values
    )


def _build_snapshots(
    panel: DailyPanel,
    *,
    spec: GuardedRotationSpec,
    validation_end: pd.Timestamp,
) -> list[_MonthlySnapshot]:
    month_indices = _month_open_indices(panel)
    end_index = _timestamp_location(panel, validation_end, name="validation_end")
    maximum_horizon = max(spec.formation_days_values)
    snapshots: list[_MonthlySnapshot] = []
    for execution_index, next_execution_index in zip(
        month_indices[:-1], month_indices[1:], strict=True
    ):
        if next_execution_index > end_index:
            break
        signal_index = execution_index - 1
        if signal_index < maximum_horizon:
            continue
        eligible = np.full(
            len(panel.symbols),
            signal_index + 1 >= spec.required_history_days,
            dtype=np.bool_,
        )
        horizon_returns: dict[int, np.ndarray] = {}
        for formation_days in spec.formation_days_values:
            start_index = signal_index - formation_days
            values = panel.close[signal_index] / panel.close[start_index] - 1.0
            if not bool(np.isfinite(values).all()):
                raise ValueError("formation returns contain nonfinite values")
            horizon_returns[formation_days] = values.astype(np.float64, copy=True)
        # Selection for the next month occurs at this completed close.  The
        # current month's open-to-last-completed-close outcome is therefore known.
        known_hold_returns = (
            panel.close[next_execution_index - 1] / panel.open[execution_index] - 1.0
        )
        if not bool(np.isfinite(known_hold_returns).all()):
            raise ValueError("known calibration returns contain nonfinite values")
        snapshots.append(
            _MonthlySnapshot(
                execution_index=execution_index,
                signal_index=signal_index,
                next_execution_index=next_execution_index,
                eligible=eligible,
                returns_by_horizon=horizon_returns,
                known_hold_returns=known_hold_returns.astype(np.float64, copy=True),
            )
        )
    return snapshots


def _stable_rank(values: np.ndarray, eligible: np.ndarray) -> list[int]:
    indexes = [int(index) for index in np.flatnonzero(eligible)]
    return sorted(indexes, key=lambda index: (-float(values[index]), index))


def _candidate_weights(
    snapshot: _MonthlySnapshot,
    params: PolicyParameters,
) -> np.ndarray:
    weights = np.zeros(len(snapshot.eligible), dtype=np.float64)
    values = snapshot.returns_by_horizon[params.formation_days]
    ranked = _stable_rank(values, snapshot.eligible)
    if len(ranked) < params.top_k:
        return weights
    eligible_values = values[snapshot.eligible]
    if len(eligible_values) == 0:
        return weights
    selected = ranked[: params.top_k]
    market_return_bps = float(np.mean(eligible_values) * 10_000.0)
    selected_return_bps = float(np.mean(values[selected]) * 10_000.0)
    if not (
        market_return_bps > params.market_threshold_bps
        and selected_return_bps > params.min_selected_formation_bps
    ):
        return weights
    weights[selected] = 1.0 / params.top_k
    return weights


def _known_selection_return_bps(
    snapshot: _MonthlySnapshot,
    weights: np.ndarray,
    *,
    round_trip_cost_bps: float,
) -> float:
    exposure = float(weights.sum())
    if exposure <= 0.0:
        return 0.0
    gross = float(np.dot(weights, snapshot.known_hold_returns))
    return gross * 10_000.0 - round_trip_cost_bps * exposure


def _compound_return_bps(values: Sequence[float]) -> float:
    wealth = 1.0
    for value in values:
        wealth *= 1.0 + float(value) / 10_000.0
    return (wealth - 1.0) * 10_000.0


def _monthly_max_drawdown_bps(values: Sequence[float]) -> float:
    wealth = 1.0
    peak = 1.0
    maximum_drawdown = 0.0
    for value in values:
        wealth *= 1.0 + float(value) / 10_000.0
        peak = max(peak, wealth)
        maximum_drawdown = min(maximum_drawdown, (wealth / peak - 1.0) * 10_000.0)
    return maximum_drawdown


def _complexity_penalty(params: PolicyParameters, spec: GuardedRotationSpec) -> tuple[str, float]:
    if (
        params.top_k == 1
        and params.market_threshold_bps == 0.0
        and params.min_selected_formation_bps == 0.0
    ):
        return "simple", spec.simple_complexity_penalty_bps
    if params.top_k >= 2 and params.market_threshold_bps >= 0.0:
        return "topk_risk", spec.topk_risk_complexity_penalty_bps
    return "generalized", spec.generalized_complexity_penalty_bps


def _calibration_concentration(weights: Sequence[np.ndarray]) -> float:
    if not weights:
        return 0.0
    exposure = np.sum(np.vstack(weights), axis=0)
    total = float(exposure.sum())
    return float(exposure.max() / total) if total > 0.0 else 0.0


def _score_policy(
    history: Sequence[_MonthlySnapshot],
    params: PolicyParameters,
    spec: GuardedRotationSpec,
) -> dict[str, float | str]:
    weights = [_candidate_weights(snapshot, params) for snapshot in history]
    returns = [
        _known_selection_return_bps(
            snapshot,
            target,
            round_trip_cost_bps=spec.selection_round_trip_cost_bps,
        )
        for snapshot, target in zip(history, weights, strict=True)
    ]
    trades = sum(float(target.sum()) > 0.0 for target in weights)
    losses = sum(value < 0.0 for value in returns)
    compounded = _compound_return_bps(returns)
    maximum_drawdown = _monthly_max_drawdown_bps(returns)
    maximum_share = _calibration_concentration(weights)
    concentration_penalty = (
        max(0.0, maximum_share - spec.concentration_limit) * spec.concentration_penalty_bps
    )
    family, family_penalty = _complexity_penalty(params, spec)
    score = (
        compounded
        - abs(maximum_drawdown) * spec.max_drawdown_weight
        - losses * spec.loss_penalty_bps
        - max(0, spec.min_calibration_trades - trades) * spec.low_trade_penalty_bps
        - concentration_penalty
        - family_penalty
    )
    return {
        "family": family,
        "selection_score": float(score),
        "calibration_compounded_return_bps": float(compounded),
        "calibration_trades": float(trades),
        "calibration_losses": float(losses),
        "calibration_max_drawdown_bps": float(maximum_drawdown),
        "calibration_max_symbol_share": float(maximum_share),
        "concentration_penalty_bps": float(concentration_penalty),
        "family_complexity_penalty_bps": float(family_penalty),
    }


def _select_policy(
    history: Sequence[_MonthlySnapshot],
    grid: Sequence[PolicyParameters],
    spec: GuardedRotationSpec,
) -> tuple[PolicyParameters | None, dict[str, float | str]]:
    rows: list[tuple[PolicyParameters, dict[str, float | str]]] = [
        (params, _score_policy(history, params, spec)) for params in grid
    ]
    rows.sort(
        key=lambda item: (
            -float(item[1]["selection_score"]),
            -float(item[1]["calibration_compounded_return_bps"]),
            -float(item[1]["calibration_trades"]),
            item[0],
        )
    )
    best_params, best_metrics = rows[0]
    # Cash is a predeclared candidate with zero score and stable priority over
    # an exactly zero active candidate.
    if float(best_metrics["selection_score"]) <= 0.0:
        return None, {
            "family": "no_trade",
            "selection_score": 0.0,
            "calibration_compounded_return_bps": 0.0,
            "calibration_trades": 0.0,
            "calibration_losses": 0.0,
            "calibration_max_drawdown_bps": 0.0,
            "calibration_max_symbol_share": 0.0,
            "concentration_penalty_bps": 0.0,
            "family_complexity_penalty_bps": 0.0,
        }
    return best_params, best_metrics


def _challenger_weights(
    snapshot: _MonthlySnapshot,
    params: PolicyParameters | None,
    baseline_weights: np.ndarray,
    spec: GuardedRotationSpec,
) -> np.ndarray:
    challenger = np.zeros(len(snapshot.eligible), dtype=np.float64)
    if params is None or float(baseline_weights.sum()) <= 0.0:
        return challenger
    values = snapshot.returns_by_horizon[params.formation_days]
    threshold_bps = max(0.0, params.min_selected_formation_bps)
    ranked = _stable_rank(values, snapshot.eligible)
    selected = [index for index in ranked if float(values[index] * 10_000.0) > threshold_bps][:2]
    for index in selected:
        challenger[index] = spec.challenger_pair_weight
    return challenger


def _fill_weight_interval(
    values: np.ndarray,
    snapshot: _MonthlySnapshot,
    target: np.ndarray,
) -> None:
    if not bool(np.isfinite(target).all()):
        raise ValueError("target weights contain nonfinite values")
    if bool((target < -1e-12).any()) or float(target.sum()) > 1.0 + 1e-12:
        raise ValueError("target weights must be long-only and fully funded")
    values[snapshot.execution_index : snapshot.next_execution_index] = target


def _selected_symbols(panel: DailyPanel, weights: np.ndarray) -> str:
    selected = [panel.symbols[index] for index in np.flatnonzero(weights > 0.0)]
    return ",".join(selected) if selected else "NO_TRADE"


def build_rotation_strategies(
    panel: DailyPanel,
    *,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    spec: GuardedRotationSpec | None = None,
) -> RotationBuildResult:
    """Build frozen causal weights for the baseline, challenger, and controls."""

    frozen = spec or GuardedRotationSpec()
    start = _utc_day(validation_start, name="validation_start")
    end = _utc_day(validation_end, name="validation_end")
    if end <= start:
        raise ValueError("validation_end must be after validation_start")
    start_index = _timestamp_location(panel, start, name="validation_start")
    end_index = _timestamp_location(panel, end, name="validation_end")
    if start.day != 1 or end.day != 1:
        raise ValueError("validation bounds must be complete calendar-month opens")

    snapshots = _build_snapshots(panel, spec=frozen, validation_end=end)
    grid = _policy_grid(frozen)
    position_by_execution = {
        snapshot.execution_index: position for position, snapshot in enumerate(snapshots)
    }
    score_snapshots = [
        snapshot for snapshot in snapshots if start_index <= snapshot.execution_index < end_index
    ]
    if not score_snapshots:
        raise ValueError("no complete score months")
    first_position = position_by_execution[score_snapshots[0].execution_index]
    if first_position < frozen.calibration_windows:
        raise ValueError("insufficient closed monthly calibration history")

    shape = (len(panel.timestamps), len(panel.symbols))
    baseline = np.zeros(shape, dtype=np.float64)
    challenger = np.zeros(shape, dtype=np.float64)
    fixed60 = np.zeros(shape, dtype=np.float64)
    candidate_rows: list[dict[str, Any]] = []
    baseline_decisions: list[dict[str, Any]] = []
    challenger_decisions: list[dict[str, Any]] = []
    fixed_decisions: list[dict[str, Any]] = []

    fixed_params = PolicyParameters(60, 1, 0.0, 0.0)
    for snapshot in score_snapshots:
        position = position_by_execution[snapshot.execution_index]
        history = snapshots[position - frozen.calibration_windows : position]
        if len(history) != frozen.calibration_windows:
            raise RuntimeError("calibration history length changed")
        params, metrics = _select_policy(history, grid, frozen)
        baseline_target = (
            np.zeros(len(panel.symbols), dtype=np.float64)
            if params is None
            else _candidate_weights(snapshot, params)
        )
        challenger_target = _challenger_weights(
            snapshot,
            params,
            baseline_target,
            frozen,
        )
        fixed_target = _candidate_weights(snapshot, fixed_params)
        _fill_weight_interval(baseline, snapshot, baseline_target)
        _fill_weight_interval(challenger, snapshot, challenger_target)
        _fill_weight_interval(fixed60, snapshot, fixed_target)

        chosen_payload: dict[str, Any] = {
            "chosen_formation_days": 0 if params is None else params.formation_days,
            "chosen_top_k": 0 if params is None else params.top_k,
            "chosen_market_threshold_bps": 0.0 if params is None else params.market_threshold_bps,
            "chosen_min_selected_formation_bps": (
                0.0 if params is None else params.min_selected_formation_bps
            ),
            **{f"chosen_{key}": value for key, value in metrics.items()},
        }
        common = {
            "signal_time": panel.timestamps[snapshot.signal_index],
            "execution_time": panel.timestamps[snapshot.execution_index],
            "hold_end": panel.timestamps[snapshot.next_execution_index],
            "max_input_time": panel.timestamps[snapshot.signal_index],
            "calibration_start": panel.timestamps[history[0].execution_index],
            "calibration_last_known_time": panel.timestamps[history[-1].next_execution_index - 1],
            **chosen_payload,
        }
        baseline_decisions.append(
            {
                "strategy_id": "guard12_baseline",
                **common,
                "selected_symbol": _selected_symbols(panel, baseline_target),
                "target_exposure": float(baseline_target.sum()),
                "maximum_pair_weight": float(baseline_target.max()),
            }
        )
        challenger_decisions.append(
            {
                "strategy_id": "guard12_cap2",
                **common,
                "selected_symbol": _selected_symbols(panel, challenger_target),
                "target_exposure": float(challenger_target.sum()),
                "maximum_pair_weight": float(challenger_target.max()),
            }
        )
        fixed_decisions.append(
            {
                "strategy_id": "fixed60_top1",
                "signal_time": panel.timestamps[snapshot.signal_index],
                "execution_time": panel.timestamps[snapshot.execution_index],
                "hold_end": panel.timestamps[snapshot.next_execution_index],
                "max_input_time": panel.timestamps[snapshot.signal_index],
                "selected_symbol": _selected_symbols(panel, fixed_target),
                "target_exposure": float(fixed_target.sum()),
                "maximum_pair_weight": float(fixed_target.max()),
            }
        )
        candidate_rows.append(
            {
                "execution_time": panel.timestamps[snapshot.execution_index],
                "eligible_symbols": int(snapshot.eligible.sum()),
                "policy_grid_size": len(grid),
                **chosen_payload,
                "baseline_selected_symbol": _selected_symbols(panel, baseline_target),
                "challenger_selected_symbol": _selected_symbols(panel, challenger_target),
            }
        )

    equal_hold = np.zeros(shape, dtype=np.float64)
    equal_hold[start_index:end_index] = 1.0 / len(panel.symbols)
    no_trade = np.zeros(shape, dtype=np.float64)
    equal_decisions = pd.DataFrame(
        [
            {
                "strategy_id": "equal_weight_hold",
                "signal_time": panel.timestamps[start_index - 1],
                "execution_time": panel.timestamps[start_index],
                "selected_symbol": ",".join(panel.symbols),
                "target_exposure": 1.0,
                "maximum_pair_weight": 1.0 / len(panel.symbols),
            }
        ]
    )
    strategies: dict[str, StrategyWeights] = {
        "guard12_baseline": StrategyWeights(
            "guard12_baseline",
            baseline,
            pd.DataFrame(baseline_decisions),
            {"spec": asdict(frozen), "role": "corrected_guard12_baseline"},
        ),
        "guard12_cap2": StrategyWeights(
            "guard12_cap2",
            challenger,
            pd.DataFrame(challenger_decisions),
            {"spec": asdict(frozen), "role": "sole_primary_challenger"},
        ),
        "fixed60_top1": StrategyWeights(
            "fixed60_top1",
            fixed60,
            pd.DataFrame(fixed_decisions),
            {"formation_days": 60, "top_k": 1, "role": "descriptive_control"},
        ),
        "equal_weight_hold": StrategyWeights(
            "equal_weight_hold",
            equal_hold,
            equal_decisions,
            {"role": "context_benchmark"},
        ),
        "no_trade": StrategyWeights(
            "no_trade",
            no_trade,
            pd.DataFrame(columns=["strategy_id", "signal_time", "execution_time"]),
            {"role": "mandatory_cash_benchmark"},
        ),
    }
    if tuple(strategies) != STRATEGY_IDS:
        raise RuntimeError("strategy order changed")
    return RotationBuildResult(strategies, pd.DataFrame(candidate_rows), len(grid))


def evaluate_rotation_strategies(
    panel: DailyPanel,
    *,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    costs: Sequence[float] = (21.0, 31.0, 51.0),
    starting_equity: float = 100.0,
    spec: GuardedRotationSpec | None = None,
) -> tuple[RotationBuildResult, ComparisonResults]:
    frozen_costs = tuple(float(cost) for cost in costs)
    if frozen_costs != (21.0, 31.0, 51.0):
        raise ValueError("frozen rotation campaign requires cost scenarios (21, 31, 51) bps")
    built = build_rotation_strategies(
        panel,
        validation_start=validation_start,
        validation_end=validation_end,
        spec=spec,
    )
    comparison = run_cost_scenarios(
        panel,
        built.strategies,
        validation_start,
        validation_end,
        costs=frozen_costs,
        starting_equity=starting_equity,
    )
    return built, comparison


def _monthly_returns(result_daily: pd.DataFrame) -> pd.Series:
    scored = result_daily.copy()
    terminal = scored["terminal_liquidation"].astype(bool)
    # Attribute the exclusive-end liquidation fee to the final scored month.
    # This keeps monthly compounding exactly aligned with terminal equity.
    scored.loc[terminal, "timestamp"] = pd.to_datetime(
        scored.loc[terminal, "timestamp"], utc=True
    ) - pd.Timedelta(days=1)
    values = scored.set_index("timestamp")["net_return_bps"].astype(float).div(10_000.0)
    return values.add(1.0).resample("ME").prod().sub(1.0)


def _moving_block_lower_bound(
    differences: np.ndarray,
    *,
    samples: int,
    block_months: int,
    seed: int,
) -> float:
    if len(differences) == 0:
        return 0.0
    block = min(block_months, len(differences))
    starts = np.arange(len(differences) - block + 1)
    rng = np.random.default_rng(seed)
    totals = np.empty(samples, dtype=np.float64)
    for sample in range(samples):
        pieces: list[float] = []
        while len(pieces) < len(differences):
            start = int(rng.choice(starts))
            pieces.extend(float(value) for value in differences[start : start + block])
        totals[sample] = float(np.sum(pieces[: len(differences)]))
    return float(np.quantile(totals, 0.10))


def _profile_diagnostics(
    result_daily: pd.DataFrame,
    *,
    starting_equity: float,
    decisions: pd.DataFrame | None = None,
) -> dict[str, Any]:
    monthly = _monthly_returns(result_daily)
    nonterminal = ~result_daily["terminal_liquidation"].astype(bool)
    scored_daily = result_daily.loc[nonterminal].copy()
    scored_daily["timestamp"] = pd.to_datetime(scored_daily["timestamp"], utc=True)
    weight_columns = [column for column in result_daily if column.startswith("weight_")]
    weights = scored_daily.set_index("timestamp")[weight_columns]
    monthly_targets = weights.resample("ME").first()
    monthly_exposure = weights.sum(axis=1).resample("ME").max()
    monthly_turnover = (
        scored_daily.set_index("timestamp")["turnover"].astype(float).resample("ME").sum()
    )
    target_active = monthly_exposure.reindex(monthly.index, fill_value=0.0) > 1e-15
    active = target_active | (
        monthly_turnover.reindex(monthly.index, fill_value=0.0) > 1e-15
    )
    midpoint = len(monthly) // 2
    first_half = float(np.prod(1.0 + monthly.iloc[:midpoint]) - 1.0)
    second_half = float(np.prod(1.0 + monthly.iloc[midpoint:]) - 1.0)
    leave_one_out: list[float] = []
    for index in np.flatnonzero(active.to_numpy()):
        mask = np.ones(len(monthly), dtype=np.bool_)
        mask[index] = False
        leave_one_out.append(float(starting_equity * np.prod(1.0 + monthly.to_numpy()[mask])))
    winning = monthly[monthly > 0.0]
    total_log_gain = float(np.log1p(monthly).sum())
    largest_winner_log_share = (
        float(np.log1p(winning.max()) / total_log_gain)
        if len(winning) and total_log_gain > 0.0
        else 0.0
    )
    compounded_growth = float(np.prod(1.0 + monthly))
    annualized_growth = (
        compounded_growth ** (12.0 / len(monthly)) - 1.0 if len(monthly) else 0.0
    )
    daily_max_drawdown = (
        abs(float(result_daily["drawdown_bps"].astype(float).min())) / 10_000.0
        if len(result_daily)
        else 0.0
    )
    calmar = annualized_growth / daily_max_drawdown if daily_max_drawdown > 0.0 else 0.0
    cvar_count = max(1, int(math.ceil(len(monthly) * 0.20))) if len(monthly) else 0
    monthly_cvar_20 = (
        float(monthly.nsmallest(cvar_count).mean()) if cvar_count else 0.0
    )
    maximum_pair_daily_weight = float(weights.max().max()) if not weights.empty else 0.0
    maximum_pair_target_weight = (
        float(decisions["maximum_pair_weight"].astype(float).max())
        if decisions is not None
        and not decisions.empty
        and "maximum_pair_weight" in decisions
        else 0.0
    )
    exposure_totals = weights.sum(axis=0)
    invested_total = float(exposure_totals.sum())
    invested_concentration = (
        float(exposure_totals.max() / invested_total) if invested_total > 0.0 else 0.0
    )
    pair_capital_month_share = (
        monthly_targets.sum(axis=0).div(len(monthly_targets)).to_dict()
        if len(monthly_targets)
        else {}
    )
    target_totals = monthly_targets.sum(axis=0)
    total_target_exposure = float(target_totals.sum())
    target_invested_concentration = (
        float(target_totals.max() / total_target_exposure)
        if total_target_exposure > 0.0
        else 0.0
    )
    return {
        "traded_months": int(active.sum()),
        "target_active_months": int(target_active.sum()),
        "winning_months": int((monthly > 0.0).sum()),
        "losing_months": int((monthly < 0.0).sum()),
        "worst_month_bps": float(monthly.min() * 10_000.0) if len(monthly) else 0.0,
        "first_half_compounded_return_bps": first_half * 10_000.0,
        "second_half_compounded_return_bps": second_half * 10_000.0,
        "minimum_leave_one_traded_month_out_equity": (
            min(leave_one_out) if leave_one_out else starting_equity
        ),
        "largest_winning_month_log_gain_share": largest_winner_log_share,
        "annualized_compounded_return": annualized_growth,
        "calmar_ratio": calmar,
        "monthly_cvar_20_bps": monthly_cvar_20 * 10_000.0,
        "maximum_pair_target_weight": maximum_pair_target_weight,
        "maximum_pair_daily_drifted_weight": maximum_pair_daily_weight,
        "pair_capital_month_share": {
            column.removeprefix("weight_"): float(value)
            for column, value in pair_capital_month_share.items()
        },
        "target_invested_concentration": target_invested_concentration,
        "invested_exposure_concentration": invested_concentration,
    }


def build_campaign_summary(
    comparison: ComparisonResults,
    *,
    starting_equity: float,
    spec: GuardedRotationSpec,
) -> tuple[dict[str, Any], pd.DataFrame]:
    required_costs = {21.0, 31.0, 51.0}
    if set(comparison.scenarios) != required_costs:
        raise ValueError("campaign summary requires exactly 21, 31, and 51-bps scenarios")
    scenario_rows: list[dict[str, Any]] = []
    diagnostics: dict[str, dict[str, Any]] = {}
    monthly_parts: list[pd.DataFrame] = []
    for cost, strategies in comparison.scenarios.items():
        for strategy_id, result in strategies.items():
            profile = _profile_diagnostics(
                result.daily,
                starting_equity=starting_equity,
                decisions=result.decisions,
            )
            key = f"{strategy_id}@{cost:g}bps"
            diagnostics[key] = profile
            scenario_rows.append({**dict(result.summary), **profile})
            monthly = _monthly_returns(result.daily)
            monthly_parts.append(
                pd.DataFrame(
                    {
                        "strategy_id": strategy_id,
                        "round_trip_cost_bps": cost,
                        "month": monthly.index,
                        "net_return_bps": monthly.to_numpy() * 10_000.0,
                    }
                )
            )

    monthly_frame = pd.concat(monthly_parts, ignore_index=True)
    primary_cost = 31.0
    if primary_cost not in comparison.scenarios:
        raise ValueError("31-bps primary scenario is required")
    baseline_monthly = _monthly_returns(
        comparison.scenarios[primary_cost]["guard12_baseline"].daily
    )
    challenger_monthly = _monthly_returns(comparison.scenarios[primary_cost]["guard12_cap2"].daily)
    if not baseline_monthly.index.equals(challenger_monthly.index):
        raise RuntimeError("paired monthly paths are misaligned")
    difference = np.log1p(challenger_monthly.to_numpy()) - np.log1p(baseline_monthly.to_numpy())
    bootstrap_lower = _moving_block_lower_bound(
        difference,
        samples=spec.bootstrap_samples,
        block_months=spec.bootstrap_block_months,
        seed=spec.bootstrap_seed,
    )
    base = comparison.scenarios[primary_cost]["guard12_baseline"]
    challenger = comparison.scenarios[primary_cost]["guard12_cap2"]
    challenger_diag = diagnostics[f"guard12_cap2@{primary_cost:g}bps"]
    stress = comparison.scenarios[51.0]["guard12_cap2"]
    historical_gates = {
        "positive_at_31bps": float(challenger.summary["ending_equity"]) > starting_equity,
        "beats_baseline_at_31bps": float(challenger.summary["ending_equity"])
        > float(base.summary["ending_equity"]),
        "drawdown_no_worse_than_baseline": float(challenger.summary["maximum_drawdown_bps"])
        >= float(base.summary["maximum_drawdown_bps"]),
        "maximum_pair_weight_at_most_50pct": float(challenger_diag["maximum_pair_target_weight"])
        <= 0.5 + 1e-12,
        "positive_first_half": float(challenger_diag["first_half_compounded_return_bps"]) > 0.0,
        "positive_second_half": float(challenger_diag["second_half_compounded_return_bps"]) > 0.0,
        "positive_at_51bps": float(stress.summary["ending_equity"]) > starting_equity,
        "leave_one_month_out_above_start": float(
            challenger_diag["minimum_leave_one_traded_month_out_equity"]
        )
        > starting_equity,
    }
    improved = all(historical_gates.values())
    payload: dict[str, Any] = {
        "status": (
            "historical_improvement_diagnostic" if improved else "historical_challenger_rejected"
        ),
        "operational_action": "NO_TRADE",
        "consumed_evidence": True,
        "scenario_summary": scenario_rows,
        "profile_diagnostics": diagnostics,
        "paired_log_return": {
            "months": len(difference),
            "challenger_minus_baseline_sum": float(difference.sum()),
            "moving_block_months": spec.bootstrap_block_months,
            "bootstrap_samples": spec.bootstrap_samples,
            "bootstrap_seed": spec.bootstrap_seed,
            "one_sided_90pct_lower_bound": bootstrap_lower,
        },
        "historical_acceptance_gates": historical_gates,
        "all_historical_gates_pass": improved,
        "promotion_eligible": False,
    }
    return payload, monthly_frame


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_rotation_artifacts(
    out: str | Path,
    *,
    built: RotationBuildResult,
    comparison: ComparisonResults,
    spec: GuardedRotationSpec,
    starting_equity: float,
    provenance: Mapping[str, Any],
    frozen_config: Mapping[str, Any],
) -> dict[str, Any]:
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    paths = write_artifacts(
        root,
        comparison,
        provenance=provenance,
        frozen_config=frozen_config,
    )
    candidates_path = root / "candidate-months.csv"
    built.candidate_months.to_csv(candidates_path, index=False)
    paths["candidate_months"] = str(candidates_path)

    summary, monthly = build_campaign_summary(
        comparison,
        starting_equity=starting_equity,
        spec=spec,
    )
    monthly_path = root / "monthly-returns.csv"
    monthly.to_csv(monthly_path, index=False)
    paths["monthly_returns"] = str(monthly_path)

    matplotlib_cache = Path("/tmp/quantbot-matplotlib-cache")
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base_cost = 31.0
    figure, axis = plt.subplots(figsize=(11, 6))
    for strategy_id in ("guard12_baseline", "guard12_cap2"):
        result = comparison.scenarios[base_cost][strategy_id]
        weight_columns = [column for column in result.daily if column.startswith("weight_")]
        mean_weights = result.daily.loc[
            ~result.daily["terminal_liquidation"].astype(bool), weight_columns
        ].mean()
        axis.bar(
            [column.removeprefix("weight_") for column in weight_columns],
            mean_weights,
            alpha=0.65,
            label=strategy_id,
        )
    axis.axhline(0.5, color="black", linestyle="--", linewidth=0.8, label="50% hard cap")
    axis.set_title("Average capital allocation by pair — 31 bps")
    axis.set_ylabel("Average target weight")
    axis.tick_params(axis="x", rotation=45)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    concentration_path = root / "capital-concentration.png"
    figure.savefig(concentration_path, dpi=160)
    plt.close(figure)
    paths["capital_concentration_plot"] = str(concentration_path)

    summary.update(
        {
            "strategy_ids": list(STRATEGY_IDS),
            "policy_grid_size": built.policy_grid_size,
            "spec": asdict(spec),
            "artifacts": paths,
        }
    )
    summary_path = root / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    paths["summary"] = str(summary_path)

    manifest = {
        str(path.relative_to(root)): _hash_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "artifact-hashes.json"
    }
    manifest_path = root / "artifact-hashes.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    paths["artifact_hashes"] = str(manifest_path)
    return {"summary": summary, "paths": paths, "artifact_hashes": manifest}


def artifact_manifest_sha256(path: str | Path) -> str:
    """Return the stable SHA-256 of a written artifact manifest."""

    return _hash_file(Path(path))


def safe_log_wealth(return_bps: float) -> float:
    """Small public helper used by report/audit code."""

    value = 1.0 + return_bps / 10_000.0
    return math.log(value) if value > 0.0 else -math.inf

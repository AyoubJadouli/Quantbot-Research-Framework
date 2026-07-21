"""Target-leaking ExtremaTargets action-space ceiling for interpretation only.

This module is not a universal upper bound on the frozen paper policy: stop,
giveback, timeout, and runtime guard actions are outside the target 3x3 matrix.
It is invalid for deployment and cannot authorize trading.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from quantbot.research.four_hour_extrema import (
    BASE_ROUND_TRIP_COST_BPS,
    MAX_EVENT_SPAN,
    PAIR_COUNT,
    ExtremaEvent,
    ExtremaTargets,
    MinuteBars,
)
from quantbot.research.four_hour_extrema_backtest import (
    PaperTrade,
    ScenarioReplay,
    replay_fixed_trades,
)

ORACLE_COST_SCENARIOS_BPS = (21.0, 31.0, 51.0)


@dataclass(frozen=True)
class HindsightOracleMetadata:
    name: str = "four_hour_extrema_hindsight_upper_bound"
    objective: str = "maximum_compounded_exact_21bps_return"
    scope: str = "positive_complete_ExtremaTargets_3x3_action_space_ceiling"
    research_only: bool = True
    target_leakage: bool = True
    uses_future_extrema: bool = True
    policy_candidate: bool = False
    deployable: bool = False
    deployment_ready: bool = False
    eligible_for_policy_selection: bool = False
    trade_authorized: bool = False
    operational_action: str = "NO_TRADE"
    one_capital_slot: bool = True
    compatibility_rule: str = "prior_exit_index_strictly_less_than_next_entry_index"
    deterministic_tie_break: str = (
        "fewer_trades_then_lower_exposure_then_lexicographic_canonical_actions"
    )
    selection_cost_bps: float = BASE_ROUND_TRIP_COST_BPS
    selection_fee_model: str = "10.5_bps_per_fill_multiplicative"
    omitted_friction: str = "spread_queue_slippage_impact_latency"
    paper_trade_prediction_fields: str = "zero_placeholders_not_model_predictions"
    warning: str = (
        "INVALID FOR DEPLOYMENT: selections use complete future 3x3 target matrices and exact "
        "future entry/exit outcomes. This bounds only that target action space; policy stop, "
        "giveback, timeout, and runtime guards are outside it. This is not a strategy."
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "objective": self.objective,
            "scope": self.scope,
            "research_only": self.research_only,
            "target_leakage": self.target_leakage,
            "uses_future_extrema": self.uses_future_extrema,
            "policy_candidate": self.policy_candidate,
            "deployable": self.deployable,
            "deployment_ready": self.deployment_ready,
            "eligible_for_policy_selection": self.eligible_for_policy_selection,
            "trade_authorized": self.trade_authorized,
            "operational_action": self.operational_action,
            "one_capital_slot": self.one_capital_slot,
            "compatibility_rule": self.compatibility_rule,
            "deterministic_tie_break": self.deterministic_tie_break,
            "selection_cost_bps": self.selection_cost_bps,
            "selection_fee_model": self.selection_fee_model,
            "omitted_friction": self.omitted_friction,
            "paper_trade_prediction_fields": self.paper_trade_prediction_fields,
            "warning": self.warning,
        }


@dataclass(frozen=True)
class OracleCandidate:
    anchor_index: int
    pair_index: int
    symbol: str
    entry_slot: int
    exit_slot: int
    entry_signal_index: int
    entry_index: int
    exit_signal_index: int
    exit_index: int
    entry_price: float
    exit_price: float
    exact_net21_bps: float

    @property
    def stable_key(self) -> tuple[int, ...]:
        return (
            self.entry_index,
            self.exit_index,
            self.pair_index,
            self.anchor_index,
            self.entry_slot,
            self.exit_slot,
        )

    @property
    def action_key(self) -> tuple[int, ...]:
        return (
            self.entry_index,
            self.pair_index,
            self.exit_index,
            self.anchor_index,
            self.entry_slot,
            self.exit_slot,
        )

    @property
    def log_weight(self) -> float:
        return math.log1p(self.exact_net21_bps / 10_000.0)


@dataclass(frozen=True)
class HindsightOracleResult:
    metadata: HindsightOracleMetadata
    score_start_index: int
    entry_anchor_stop_index: int
    score_stop_index: int
    candidate_count: int
    selected_candidates: tuple[OracleCandidate, ...]
    trades: tuple[PaperTrade, ...]
    scenarios: dict[float, ScenarioReplay]
    objective_total_log_return: float
    objective_log10_equity_multiple: float

    @property
    def selected_trade_count(self) -> int:
        return len(self.trades)


def _validate_window(
    rows: int,
    *,
    score_start_index: int,
    entry_anchor_stop_index: int,
    score_stop_index: int,
) -> None:
    if not (
        0 <= score_start_index < entry_anchor_stop_index < score_stop_index <= rows
    ):
        raise ValueError("invalid hindsight-oracle score boundaries")
    if entry_anchor_stop_index + MAX_EVENT_SPAN > score_stop_index:
        raise ValueError("oracle anchor embargo must preserve the 240-minute event horizon")


def _validate_complete_event_table(targets: ExtremaTargets) -> dict[tuple[int, int], ExtremaEvent]:
    complete_groups = {
        (int(anchor), int(pair)) for anchor, pair in np.argwhere(targets.event_valid)
    }
    events = {(event.anchor_index, event.pair_index): event for event in targets.events}
    if len(events) != len(targets.events) or set(events) != complete_groups:
        raise ValueError("targets.events must describe every complete anchor/pair exactly once")
    return events


def _validate_event_identity(
    bars: MinuteBars,
    targets: ExtremaTargets,
    event: ExtremaEvent,
) -> None:
    anchor = event.anchor_index
    pair = event.pair_index
    rows = len(bars.timestamps_ns)
    if not 0 <= anchor < rows or not 0 <= pair < PAIR_COUNT:
        raise ValueError("oracle event identity is outside the synchronized panel")
    all_indices = (*event.entry_indices, event.peak_index, *event.exit_indices)
    if any(index < 0 or index >= rows for index in all_indices):
        raise ValueError("oracle event execution geometry is outside the synchronized panel")
    if event.anchor_time_ns != int(bars.timestamps_ns[anchor]):
        raise ValueError("oracle event anchor timestamp does not match bars")
    if event.symbol != bars.symbols[pair]:
        raise ValueError("oracle event symbol does not match canonical pair order")
    if not np.array_equal(targets.entry_indices[anchor, pair], event.entry_indices):
        raise ValueError("oracle event entry indices do not match dense targets")
    if not np.array_equal(targets.exit_indices[anchor, pair], event.exit_indices):
        raise ValueError("oracle event exit indices do not match dense targets")
    if int(targets.peak_indices[anchor, pair]) != event.peak_index:
        raise ValueError("oracle event peak index does not match dense targets")
    if not np.array_equal(targets.entry_available[anchor, pair], event.entry_available):
        raise ValueError("oracle event entry availability does not match dense targets")
    if not np.allclose(
        targets.net21_bps[anchor, pair],
        np.asarray(event.net21_bps),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    ):
        raise ValueError("oracle event return matrix does not match dense targets")
    if not np.array_equal(
        targets.joint_acceptable[anchor, pair], event.joint_acceptable
    ):
        raise ValueError("oracle event acceptable matrix does not match dense targets")
    if not np.array_equal(
        targets.entry_acceptable[anchor, pair], event.entry_acceptable
    ) or not np.array_equal(
        targets.exit_acceptable[anchor, pair], event.exit_acceptable
    ):
        raise ValueError("oracle event point labels do not match dense targets")
    if not np.allclose(
        targets.best_entry_net21_bps[anchor, pair],
        np.asarray(event.best_entry_net21_bps),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    ):
        raise ValueError("oracle event best-entry targets do not match dense targets")
    if bool(targets.no_opportunity[anchor, pair]) != event.no_opportunity:
        raise ValueError("oracle event opportunity flag does not match dense targets")
    matrix = np.asarray(event.net21_bps, dtype=np.float64)
    available = np.asarray(event.entry_available, dtype=bool)
    expected_joint = (matrix > 0.0) & available[:, None]
    if not np.array_equal(expected_joint, event.joint_acceptable):
        raise ValueError("oracle event availability/return matrix is internally inconsistent")
    if not np.array_equal(expected_joint.any(axis=1), event.entry_acceptable) or not np.array_equal(
        expected_joint.any(axis=0), event.exit_acceptable
    ):
        raise ValueError("oracle event acceptable point sets are internally inconsistent")
    expected_best = matrix.max(axis=1)
    expected_best[~available] = np.nan
    if not np.allclose(
        expected_best,
        np.asarray(event.best_entry_net21_bps),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    ):
        raise ValueError("oracle event best-entry values are internally inconsistent")
    if event.no_opportunity != (not bool(expected_joint.any())):
        raise ValueError("oracle event opportunity flag is internally inconsistent")
    if event.entry_decision_indices != tuple(index - 1 for index in event.entry_indices):
        raise ValueError("oracle event entry decisions violate next-open timing")
    if event.exit_decision_indices != tuple(index - 1 for index in event.exit_indices):
        raise ValueError("oracle event exit decisions violate next-open timing")
    if event.peak_time_ns != int(bars.timestamps_ns[event.peak_index]):
        raise ValueError("oracle event peak timestamp does not match bars")


def enumerate_positive_oracle_candidates(
    bars: MinuteBars,
    targets: ExtremaTargets,
    *,
    score_start_index: int,
    entry_anchor_stop_index: int,
    score_stop_index: int,
) -> tuple[OracleCandidate, ...]:
    """Enumerate future-aware positive cells inside one embargoed score month."""

    rows = len(bars.timestamps_ns)
    if targets.event_valid.shape != (rows, PAIR_COUNT):
        raise ValueError("oracle targets do not align with bars")
    _validate_window(
        rows,
        score_start_index=score_start_index,
        entry_anchor_stop_index=entry_anchor_stop_index,
        score_stop_index=score_stop_index,
    )
    events = _validate_complete_event_table(targets)
    one_way_fee = BASE_ROUND_TRIP_COST_BPS / 2.0 / 10_000.0
    candidates: list[OracleCandidate] = []
    for group in sorted(events):
        event = events[group]
        if not score_start_index <= event.anchor_index < entry_anchor_stop_index:
            continue
        _validate_event_identity(bars, targets, event)
        for entry_slot, entry_index in enumerate(event.entry_indices):
            for exit_slot, exit_index in enumerate(event.exit_indices):
                net21 = float(event.net21_bps[entry_slot][exit_slot])
                available = bool(event.entry_available[entry_slot])
                expected_acceptable = available and net21 > 0.0
                if bool(event.joint_acceptable[entry_slot][exit_slot]) != expected_acceptable:
                    raise ValueError("oracle event joint acceptability is inconsistent")
                if not math.isfinite(net21):
                    raise ValueError("complete oracle event returns must be finite")
                recomputed = (
                    float(bars.opens[exit_index, event.pair_index])
                    / float(bars.opens[entry_index, event.pair_index])
                    * (1.0 - one_way_fee) ** 2
                    - 1.0
                ) * 10_000.0
                if not math.isclose(net21, recomputed, rel_tol=1e-11, abs_tol=1e-8):
                    raise ValueError("oracle event net return does not reconcile to exact fees")
                if not expected_acceptable:
                    continue
                if not (
                    score_start_index <= entry_index < exit_index < score_stop_index
                ):
                    raise ValueError("eligible oracle event crosses its score-month boundary")
                candidates.append(
                    OracleCandidate(
                        anchor_index=event.anchor_index,
                        pair_index=event.pair_index,
                        symbol=event.symbol,
                        entry_slot=entry_slot,
                        exit_slot=exit_slot,
                        entry_signal_index=event.entry_decision_indices[entry_slot],
                        entry_index=entry_index,
                        exit_signal_index=event.exit_decision_indices[exit_slot],
                        exit_index=exit_index,
                        entry_price=float(bars.opens[entry_index, event.pair_index]),
                        exit_price=float(bars.opens[exit_index, event.pair_index]),
                        exact_net21_bps=net21,
                    )
                )
    return tuple(sorted(candidates, key=lambda candidate: candidate.stable_key))


def select_compounded_oracle_intervals(
    candidates: tuple[OracleCandidate, ...],
) -> tuple[OracleCandidate, ...]:
    """Maximum-product strict non-overlap scheduling in O(N log N)."""

    ordered = tuple(
        sorted(
            candidates,
            key=lambda candidate: (
                candidate.exit_index,
                candidate.entry_index,
                candidate.pair_index,
                candidate.anchor_index,
                candidate.entry_slot,
                candidate.exit_slot,
            ),
        )
    )
    for candidate in ordered:
        if not math.isfinite(candidate.exact_net21_bps) or candidate.exact_net21_bps <= 0.0:
            raise ValueError("oracle scheduling accepts only finite positive intervals")
        if candidate.entry_index >= candidate.exit_index:
            raise ValueError("oracle candidate interval must have positive duration")
    exits = [candidate.exit_index for candidate in ordered]
    best_weight = [0.0] * (len(ordered) + 1)
    best_trade_count = [0] * (len(ordered) + 1)
    best_exposure = [0] * (len(ordered) + 1)
    take = [False] * (len(ordered) + 1)
    predecessor_count = [0] * (len(ordered) + 1)

    def path_indices(end_count: int) -> tuple[int, ...]:
        path: list[int] = []
        cursor = end_count
        while cursor > 0:
            if take[cursor]:
                path.append(cursor - 1)
                cursor = predecessor_count[cursor]
            else:
                cursor -= 1
        path.reverse()
        return tuple(path)

    for count, candidate in enumerate(ordered, start=1):
        prior_count = bisect_left(exits, candidate.entry_index, 0, count - 1)
        include_weight = best_weight[prior_count] + candidate.log_weight
        exclude_weight = best_weight[count - 1]
        predecessor_count[count] = prior_count
        include_trades = best_trade_count[prior_count] + 1
        exclude_trades = best_trade_count[count - 1]
        include_exposure = (
            best_exposure[prior_count] + candidate.exit_index - candidate.entry_index
        )
        exclude_exposure = best_exposure[count - 1]
        choose_include = include_weight > exclude_weight
        if include_weight == exclude_weight:
            if include_trades != exclude_trades:
                choose_include = include_trades < exclude_trades
            elif include_exposure != exclude_exposure:
                choose_include = include_exposure < exclude_exposure
            else:
                include_path = path_indices(prior_count) + (count - 1,)
                exclude_path = path_indices(count - 1)
                include_keys = tuple(ordered[index].action_key for index in include_path)
                exclude_keys = tuple(ordered[index].action_key for index in exclude_path)
                choose_include = include_keys < exclude_keys
        if choose_include:
            best_weight[count] = include_weight
            best_trade_count[count] = include_trades
            best_exposure[count] = include_exposure
            take[count] = True
        else:
            best_weight[count] = exclude_weight
            best_trade_count[count] = exclude_trades
            best_exposure[count] = exclude_exposure

    selected: list[OracleCandidate] = []
    cursor = len(ordered)
    while cursor > 0:
        if take[cursor]:
            selected.append(ordered[cursor - 1])
            cursor = predecessor_count[cursor]
        else:
            cursor -= 1
    selected.reverse()
    for previous, current in zip(selected, selected[1:], strict=False):
        if previous.exit_index >= current.entry_index:
            raise RuntimeError("hindsight oracle produced overlapping capital intervals")
    return tuple(selected)


def _paper_trades(
    bars: MinuteBars, candidates: tuple[OracleCandidate, ...]
) -> tuple[PaperTrade, ...]:
    return tuple(
        PaperTrade(
            pair_index=candidate.pair_index,
            symbol=candidate.symbol,
            anchor_index=candidate.anchor_index,
            signal_index=candidate.entry_signal_index,
            entry_index=candidate.entry_index,
            exit_signal_index=candidate.exit_signal_index,
            exit_index=candidate.exit_index,
            entry_price=candidate.entry_price,
            exit_price=candidate.exit_price,
            exit_reason="hindsight_oracle_target_exit",
            event_age_minutes=candidate.exit_index - candidate.anchor_index,
            holding_minutes=candidate.exit_index - candidate.entry_index,
            predicted_entry_probability=0.0,
            predicted_q10_net_bps=0.0,
            predicted_exit_probability=0.0,
        )
        for candidate in candidates
    )


def run_hindsight_oracle_upper_bound(
    bars: MinuteBars,
    targets: ExtremaTargets,
    *,
    score_start_index: int,
    entry_anchor_stop_index: int,
    score_stop_index: int,
    starting_equity: float = 100.0,
) -> HindsightOracleResult:
    """Return the non-deployable ExtremaTargets action-space hindsight ceiling."""

    candidates = enumerate_positive_oracle_candidates(
        bars,
        targets,
        score_start_index=score_start_index,
        entry_anchor_stop_index=entry_anchor_stop_index,
        score_stop_index=score_stop_index,
    )
    selected = select_compounded_oracle_intervals(candidates)
    trades = _paper_trades(bars, selected)
    scenarios = replay_fixed_trades(
        bars,
        trades,
        start_index=score_start_index,
        stop_index=score_stop_index,
        cost_scenarios_bps=ORACLE_COST_SCENARIOS_BPS,
        starting_equity=starting_equity,
    )
    log_objective = sum(candidate.log_weight for candidate in selected)
    objective_bps = math.expm1(log_objective) * 10_000.0
    if not math.isclose(
        objective_bps,
        scenarios[BASE_ROUND_TRIP_COST_BPS].summary.compounded_return_bps,
        rel_tol=1e-11,
        abs_tol=1e-8,
    ):
        raise RuntimeError("oracle objective does not reconcile to its 21-bps replay")
    return HindsightOracleResult(
        metadata=HindsightOracleMetadata(),
        score_start_index=score_start_index,
        entry_anchor_stop_index=entry_anchor_stop_index,
        score_stop_index=score_stop_index,
        candidate_count=len(candidates),
        selected_candidates=selected,
        trades=trades,
        scenarios=scenarios,
        objective_total_log_return=log_objective,
        objective_log10_equity_multiple=log_objective / math.log(10.0),
    )


__all__ = [
    "HindsightOracleMetadata",
    "HindsightOracleResult",
    "ORACLE_COST_SCENARIOS_BPS",
    "OracleCandidate",
    "enumerate_positive_oracle_candidates",
    "run_hindsight_oracle_upper_bound",
    "select_compounded_oracle_intervals",
]

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pytest

from quantbot.research.four_hour_extrema import (
    BASE_ROUND_TRIP_COST_BPS,
    PAIR_COUNT,
    SYMBOLS,
    ExtremaEvent,
    ExtremaTargets,
    MinuteBars,
)
from quantbot.research.four_hour_extrema_oracle import (
    OracleCandidate,
    enumerate_positive_oracle_candidates,
    run_hindsight_oracle_upper_bound,
    select_compounded_oracle_intervals,
)


@dataclass(frozen=True)
class _EventSpec:
    anchor: int
    pair: int
    exit_index: int
    net21_bps: float
    later_exit_net21_bps: tuple[float | None, float | None] = (None, None)


def _float_matrix(
    values: np.ndarray,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    return (
        (float(values[0, 0]), float(values[0, 1]), float(values[0, 2])),
        (float(values[1, 0]), float(values[1, 1]), float(values[1, 2])),
        (float(values[2, 0]), float(values[2, 1]), float(values[2, 2])),
    )


def _bool_matrix(
    values: np.ndarray,
) -> tuple[
    tuple[bool, bool, bool],
    tuple[bool, bool, bool],
    tuple[bool, bool, bool],
]:
    return (
        (bool(values[0, 0]), bool(values[0, 1]), bool(values[0, 2])),
        (bool(values[1, 0]), bool(values[1, 1]), bool(values[1, 2])),
        (bool(values[2, 0]), bool(values[2, 1]), bool(values[2, 2])),
    )


def _bars_and_targets(
    specifications: list[_EventSpec], rows: int = 300
) -> tuple[MinuteBars, ExtremaTargets]:
    timestamps = np.arange(rows, dtype=np.int64) * 60_000_000_000
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float64)
    one_way_fee = BASE_ROUND_TRIP_COST_BPS / 2.0 / 10_000.0
    for spec in specifications:
        entry_index = spec.anchor + 1
        opens[entry_index, spec.pair] = 100.0
        opens[spec.exit_index, spec.pair] = (
            100.0
            * (1.0 + spec.net21_bps / 10_000.0)
            / (1.0 - one_way_fee) ** 2
        )
        for offset, optional_net in enumerate(spec.later_exit_net21_bps, start=1):
            if optional_net is not None:
                opens[spec.exit_index + offset, spec.pair] = (
                    100.0
                    * (1.0 + optional_net / 10_000.0)
                    / (1.0 - one_way_fee) ** 2
                )
    highs = opens * 1.001
    lows = opens * 0.999
    closes = opens.copy()
    bars = MinuteBars(timestamps, SYMBOLS, opens, highs, lows, closes)

    base = (rows, PAIR_COUNT)
    event_mask = np.zeros(base, dtype=bool)
    event_valid = np.zeros(base, dtype=bool)
    no_opportunity = np.zeros(base, dtype=bool)
    entry_indices = np.full((*base, 3), -1, dtype=np.int64)
    entry_available = np.zeros((*base, 3), dtype=bool)
    peak_indices = np.full(base, -1, dtype=np.int64)
    exit_indices = np.full((*base, 3), -1, dtype=np.int64)
    net21 = np.full((*base, 3, 3), np.nan, dtype=np.float64)
    joint_acceptable = np.zeros((*base, 3, 3), dtype=bool)
    entry_acceptable = np.zeros((*base, 3), dtype=bool)
    exit_acceptable = np.zeros((*base, 3), dtype=bool)
    best_entry = np.full((*base, 3), np.nan, dtype=np.float64)
    events: list[ExtremaEvent] = []
    for spec in specifications:
        entries = (spec.anchor + 1, spec.anchor + 2, spec.anchor + 3)
        exits = (spec.exit_index, spec.exit_index + 1, spec.exit_index + 2)
        entry_prices = bars.opens[np.asarray(entries), spec.pair]
        exit_prices = bars.opens[np.asarray(exits), spec.pair]
        matrix = (
            exit_prices[None, :]
            / entry_prices[:, None]
            * (1.0 - one_way_fee) ** 2
            - 1.0
        ) * 10_000.0
        available = np.array([True, False, False], dtype=bool)
        acceptable = (matrix > 0.0) & available[:, None]
        entry_ok = acceptable.any(axis=1)
        exit_ok = acceptable.any(axis=0)
        best = matrix.max(axis=1)
        best[~available] = np.nan
        peak = spec.exit_index - 1

        event_mask[spec.anchor, spec.pair] = True
        event_valid[spec.anchor, spec.pair] = True
        no_opportunity[spec.anchor, spec.pair] = not bool(acceptable.any())
        entry_indices[spec.anchor, spec.pair] = entries
        entry_available[spec.anchor, spec.pair] = available
        peak_indices[spec.anchor, spec.pair] = peak
        exit_indices[spec.anchor, spec.pair] = exits
        net21[spec.anchor, spec.pair] = matrix
        joint_acceptable[spec.anchor, spec.pair] = acceptable
        entry_acceptable[spec.anchor, spec.pair] = entry_ok
        exit_acceptable[spec.anchor, spec.pair] = exit_ok
        best_entry[spec.anchor, spec.pair] = best
        events.append(
            ExtremaEvent(
                anchor_index=spec.anchor,
                anchor_time_ns=int(timestamps[spec.anchor]),
                pair_index=spec.pair,
                symbol=SYMBOLS[spec.pair],
                range4_bps=100.0,
                entry_indices=entries,
                entry_decision_indices=(entries[0] - 1, entries[1] - 1, entries[2] - 1),
                entry_available=(True, False, False),
                peak_index=peak,
                peak_time_ns=int(timestamps[peak]),
                exit_indices=exits,
                exit_decision_indices=(exits[0] - 1, exits[1] - 1, exits[2] - 1),
                net21_bps=_float_matrix(matrix),
                joint_acceptable=_bool_matrix(acceptable),
                entry_acceptable=(bool(entry_ok[0]), bool(entry_ok[1]), bool(entry_ok[2])),
                exit_acceptable=(bool(exit_ok[0]), bool(exit_ok[1]), bool(exit_ok[2])),
                best_entry_net21_bps=(float(best[0]), float(best[1]), float(best[2])),
                no_opportunity=not bool(acceptable.any()),
            )
        )
    targets = ExtremaTargets(
        event_mask=event_mask,
        event_valid=event_valid,
        no_opportunity=no_opportunity,
        entry_indices=entry_indices,
        entry_available=entry_available,
        peak_indices=peak_indices,
        exit_indices=exit_indices,
        net21_bps=net21,
        joint_acceptable=joint_acceptable,
        entry_acceptable=entry_acceptable,
        exit_acceptable=exit_acceptable,
        best_entry_net21_bps=best_entry,
        events=tuple(events),
    )
    return bars, targets


def _candidate(
    *, pair: int, entry: int, exit_index: int, net21_bps: float
) -> OracleCandidate:
    return OracleCandidate(
        anchor_index=entry - 1,
        pair_index=pair,
        symbol=SYMBOLS[pair],
        entry_slot=0,
        exit_slot=0,
        entry_signal_index=entry - 1,
        entry_index=entry,
        exit_signal_index=exit_index - 1,
        exit_index=exit_index,
        entry_price=100.0,
        exit_price=101.0,
        exact_net21_bps=net21_bps,
    )


def test_oracle_weighted_schedule_beats_greedy_single_interval_and_replays_costs() -> None:
    bars, targets = _bars_and_targets(
        [
            _EventSpec(anchor=10, pair=0, exit_index=50, net21_bps=5_000.0),
            _EventSpec(anchor=10, pair=1, exit_index=20, net21_bps=2_000.0),
            _EventSpec(anchor=20, pair=2, exit_index=50, net21_bps=3_000.0),
        ]
    )
    result = run_hindsight_oracle_upper_bound(
        bars,
        targets,
        score_start_index=0,
        entry_anchor_stop_index=60,
        score_stop_index=300,
    )
    assert result.candidate_count == 3
    assert [trade.pair_index for trade in result.trades] == [1, 2]
    assert [(trade.entry_index, trade.exit_index) for trade in result.trades] == [
        (11, 20),
        (21, 50),
    ]
    assert result.scenarios[21.0].summary.ending_equity == pytest.approx(156.0)
    assert result.scenarios[31.0].summary.ending_equity < 156.0
    assert result.scenarios[51.0].summary.ending_equity < (
        result.scenarios[31.0].summary.ending_equity
    )
    assert all(trade.exit_reason == "hindsight_oracle_target_exit" for trade in result.trades)
    metadata = result.metadata.to_dict()
    assert metadata["target_leakage"] is True
    assert metadata["uses_future_extrema"] is True
    assert metadata["research_only"] is True
    assert metadata["policy_candidate"] is False
    assert metadata["deployable"] is False
    assert metadata["deployment_ready"] is False
    assert metadata["eligible_for_policy_selection"] is False
    assert metadata["operational_action"] == "NO_TRADE"
    assert "INVALID FOR DEPLOYMENT" in str(metadata["warning"])
    assert "action_space_ceiling" in str(metadata["scope"])
    assert result.objective_total_log_return == pytest.approx(np.log(1.2) + np.log(1.3))
    assert result.objective_log10_equity_multiple == pytest.approx(np.log10(1.56))

    shuffled = replace(targets, events=tuple(reversed(targets.events)))
    repeated = run_hindsight_oracle_upper_bound(
        bars,
        shuffled,
        score_start_index=0,
        entry_anchor_stop_index=60,
        score_stop_index=300,
    )
    assert repeated.selected_candidates == result.selected_candidates
    assert repeated.trades == result.trades


def test_scheduler_requires_strict_separation_and_uses_stable_ties() -> None:
    first = _candidate(pair=1, entry=11, exit_index=20, net21_bps=1_000.0)
    touches_same_open = _candidate(pair=2, entry=20, exit_index=30, net21_bps=2_000.0)
    selected = select_compounded_oracle_intervals((first, touches_same_open))
    assert selected == (touches_same_open,)

    lower_pair = _candidate(pair=0, entry=40, exit_index=50, net21_bps=1_000.0)
    higher_pair = _candidate(pair=1, entry=40, exit_index=50, net21_bps=1_000.0)
    tied = select_compounded_oracle_intervals((higher_pair, lower_pair))
    assert tied == (lower_pair,)

    longer = _candidate(pair=0, entry=60, exit_index=80, net21_bps=1_000.0)
    shorter = _candidate(pair=3, entry=70, exit_index=80, net21_bps=1_000.0)
    exposure_tie = select_compounded_oracle_intervals((longer, shorter))
    assert exposure_tie == (shorter,)


def test_oracle_keeps_nonmaximal_event_cell_when_it_enables_more_growth() -> None:
    bars, targets = _bars_and_targets(
        [
            _EventSpec(
                anchor=10,
                pair=0,
                exit_index=20,
                net21_bps=400.0,
                later_exit_net21_bps=(None, 1_000.0),
            ),
            _EventSpec(anchor=20, pair=1, exit_index=30, net21_bps=700.0),
        ]
    )
    result = run_hindsight_oracle_upper_bound(
        bars,
        targets,
        score_start_index=0,
        entry_anchor_stop_index=60,
        score_stop_index=300,
    )
    assert result.candidate_count == 3
    assert [(trade.pair_index, trade.exit_index) for trade in result.trades] == [
        (0, 20),
        (1, 30),
    ]
    assert result.scenarios[21.0].summary.ending_equity == pytest.approx(111.28)


def test_oracle_filters_outside_anchor_window_and_rejects_bad_embargo() -> None:
    bars, targets = _bars_and_targets(
        [
            _EventSpec(anchor=10, pair=0, exit_index=30, net21_bps=500.0),
            _EventSpec(anchor=70, pair=1, exit_index=90, net21_bps=600.0),
        ]
    )
    candidates = enumerate_positive_oracle_candidates(
        bars,
        targets,
        score_start_index=0,
        entry_anchor_stop_index=60,
        score_stop_index=300,
    )
    assert len(candidates) == 1
    assert candidates[0].anchor_index == 10
    with pytest.raises(ValueError, match="anchor embargo"):
        run_hindsight_oracle_upper_bound(
            bars,
            targets,
            score_start_index=0,
            entry_anchor_stop_index=61,
            score_stop_index=300,
        )


def test_oracle_with_no_positive_cells_is_flat_and_still_non_deployable() -> None:
    bars, targets = _bars_and_targets(
        [_EventSpec(anchor=10, pair=0, exit_index=30, net21_bps=-10.0)]
    )
    result = run_hindsight_oracle_upper_bound(
        bars,
        targets,
        score_start_index=0,
        entry_anchor_stop_index=60,
        score_stop_index=300,
    )
    assert result.candidate_count == 0
    assert result.trades == ()
    assert result.scenarios[21.0].summary.ending_equity == 100.0
    assert not result.metadata.deployable

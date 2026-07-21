from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pytest

from quantbot.domain.signals import SignalProposal, SignalSide
from quantbot.strategy.overwiner import OverWinerStrategy, OverWinerStrategyConfig


def _row(**updates: object) -> pd.Series:
    values: dict[str, object] = {
        "timestamp": "2026-07-01T00:00:00+00:00",
        "symbol": "SOLUSDT",
        "_overwiner_model_ready": True,
        "_overwiner_schema_match": True,
        "_overwiner_selected_symbol": "SOLUSDT",
        "_overwiner_entry_probability": "0.82",
        "_overwiner_expected_net_bps": "35",
        "_overwiner_uncertainty": "0.08",
        "_overwiner_exit_now": False,
        "stale_flag": False,
        "gap_flag": False,
    }
    values.update(updates)
    return pd.Series(values)


def test_overwiner_emits_signal_proposal_for_valid_net_entry() -> None:
    strategy = OverWinerStrategy(OverWinerStrategyConfig(), "SOLUSDT")

    signal = strategy.propose(_row(), has_position=False)

    assert isinstance(signal, SignalProposal)
    assert signal.side == SignalSide.BUY
    assert signal.symbol == "SOLUSDT"
    assert signal.strength_bps == Decimal("35")
    assert signal.confidence == Decimal("0.82")
    assert signal.metadata["roundtrip_fee_bps"] == "21"
    assert signal.metadata["expected_net_is_after_roundtrip_fee"] is True
    assert signal.metadata["paper_only"] is True
    assert signal.metadata["risk_review_required"] is False


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"_overwiner_model_ready": False}, "model_not_ready"),
        ({"_overwiner_schema_match": False}, "model_schema_mismatch"),
        ({"_overwiner_selected_symbol": "NO_TRADE"}, "model_selected_no_trade"),
        ({"_overwiner_selected_symbol": "BTCUSDT"}, "selected_symbol_mismatch"),
        ({"symbol": "BTCUSDT"}, "row_symbol_mismatch"),
        ({"_overwiner_entry_probability": "0.69"}, "entry_probability_below_threshold"),
        ({"_overwiner_expected_net_bps": "0"}, "expected_net_below_threshold"),
        ({"_overwiner_uncertainty": "0.21"}, "uncertainty_above_threshold"),
        ({"stale_flag": True}, "stale_data"),
        ({"gap_flag": True}, "missing_or_gapped_data"),
    ],
)
def test_overwiner_entry_fails_closed_when_any_gate_fails(
    updates: dict[str, object],
    reason: str,
) -> None:
    strategy = OverWinerStrategy(OverWinerStrategyConfig(), "SOLUSDT")

    signal = strategy.propose(_row(**updates), has_position=False)

    assert signal.side == SignalSide.HOLD
    assert signal.abstain
    assert reason in signal.abstention_reasons


def test_overwiner_thresholds_are_configurable() -> None:
    strategy = OverWinerStrategy(
        OverWinerStrategyConfig(
            minimum_entry_probability=Decimal("0.80"),
            minimum_expected_net_bps=Decimal("30"),
            maximum_uncertainty=Decimal("0.10"),
        ),
        "SOLUSDT",
    )

    signal = strategy.propose(_row(), has_position=False)

    assert signal.side == SignalSide.BUY


def test_overwiner_holds_existing_position_without_explicit_exit() -> None:
    strategy = OverWinerStrategy(OverWinerStrategyConfig(), "SOLUSDT")

    signal = strategy.propose(_row(_overwiner_exit_now=False), has_position=True)

    assert signal.side == SignalSide.HOLD
    assert not signal.abstain
    assert signal.metadata["risk_review_required"] is False


def test_overwiner_sells_only_on_healthy_explicit_exit() -> None:
    strategy = OverWinerStrategy(OverWinerStrategyConfig(), "SOLUSDT")

    signal = strategy.propose(_row(_overwiner_exit_now=True), has_position=True)

    assert signal.side == SignalSide.SELL
    assert signal.metadata["risk_reducing"] is True
    assert signal.metadata["exit_reason"] == "model_exit_now"
    assert signal.metadata["paper_only"] is True


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"_overwiner_model_ready": False}, "model_not_ready"),
        ({"_overwiner_schema_match": False}, "model_schema_mismatch"),
        ({"stale_flag": True}, "stale_data"),
        ({"gap_flag": True}, "missing_or_gapped_data"),
    ],
)
def test_overwiner_blocks_explicit_exit_when_health_gate_fails(
    updates: dict[str, object],
    reason: str,
) -> None:
    strategy = OverWinerStrategy(OverWinerStrategyConfig(), "SOLUSDT")

    signal = strategy.propose(
        _row(_overwiner_exit_now=True, **updates),
        has_position=True,
    )

    assert signal.side == SignalSide.HOLD
    assert signal.abstain
    assert reason in signal.abstention_reasons
    assert signal.metadata["risk_review_required"] is True


def test_overwiner_blocks_exit_when_model_health_is_unknown() -> None:
    strategy = OverWinerStrategy(OverWinerStrategyConfig(), "SOLUSDT")

    signal = strategy.propose(
        _row(_overwiner_model_ready=None, _overwiner_exit_now=True),
        has_position=True,
    )

    assert signal.side == SignalSide.HOLD
    assert signal.abstain
    assert "model_ready_state_unknown" in signal.abstention_reasons
    assert signal.metadata["risk_review_required"] is True
    assert "model_ready_state_unknown" in signal.metadata["risk_review_reasons"]


def test_overwiner_missing_exit_state_holds_for_risk_review() -> None:
    strategy = OverWinerStrategy(OverWinerStrategyConfig(), "SOLUSDT")
    row = _row().drop(labels=["_overwiner_exit_now"])

    signal = strategy.propose(row, has_position=True)

    assert signal.side == SignalSide.HOLD
    assert signal.abstain
    assert signal.abstention_reasons == ("exit_model_state_unknown",)
    assert signal.metadata["risk_review_required"] is True


def test_overwiner_invalid_timestamp_fails_closed() -> None:
    strategy = OverWinerStrategy(OverWinerStrategyConfig(), "SOLUSDT")

    signal = strategy.propose(_row(timestamp="not-a-timestamp"), has_position=False)

    assert signal.side == SignalSide.HOLD
    assert signal.abstain
    assert signal.abstention_reasons == ("missing_or_invalid_timestamp",)
    assert signal.metadata["risk_review_required"] is True

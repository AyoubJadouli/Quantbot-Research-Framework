from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from quantbot.ml.gru_competing_risk import (
    POLICIES,
    EntryRule,
    GRUCompetingRiskModel,
    add_competing_risk_labels,
    backtest_dynamic_predictions,
    select_dynamic_policies,
)
from quantbot.ml.multitimeframe_sequence import SequenceModelConfig


def _candles(rows: int = 16) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="5min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": "BTCUSDT",
            "open": 100.0,
            "high": 100.1,
            "low": 99.9,
            "close": 100.0,
            "volume": 1.0,
        }
    )


def test_competing_risk_label_resolves_same_bar_collision_stop_first() -> None:
    frame = _candles()
    frame.loc[1, "high"] = 100.5
    frame.loc[1, "low"] = 99.8

    labeled = add_competing_risk_labels(frame)

    assert POLICIES[0].net_target_bps == 30
    assert POLICIES[0].gross_stop_bps == 20
    assert labeled.loc[0, "policy_outcome_0"] == 1


def test_competing_risk_label_accounts_for_fees_in_target() -> None:
    frame = _candles()
    frame["low"] = 100.0
    frame.loc[1, "high"] = 100.49
    below_target = add_competing_risk_labels(frame)
    frame.loc[1, "high"] = 100.5
    at_target = add_competing_risk_labels(frame)

    assert below_target.loc[0, "policy_outcome_0"] == 2
    assert at_target.loc[0, "policy_outcome_0"] == 0


def test_gru_competing_risk_output_contract() -> None:
    config = SequenceModelConfig(
        architecture="gru",
        hidden_size=24,
        recurrent_layers=1,
        temporal_pooling="attention",
        residual_connection=True,
    )
    model = GRUCompetingRiskModel(config, symbol_count=3)

    outputs = model(torch.zeros(2, 6, 5, 14), torch.tensor([0, 2]))

    assert outputs["outcome_logits"].shape == (2, len(POLICIES), 3)
    assert outputs["timeout_returns"].shape == (2, 4)
    assert outputs["timeframe_weights"].shape == (2, 6)


def test_dynamic_policy_selection_fails_closed_without_allowed_policy() -> None:
    probabilities = np.zeros((1, len(POLICIES), 3), dtype="float32")
    probabilities[:, :, 1] = 0.8
    probabilities[:, :, 2] = 0.2
    rule = EntryRule(0.7, 0.2, 5.0, 0.5)

    selected = select_dynamic_policies(probabilities, np.zeros((1, 4)), rule)

    assert not bool(selected["accepted"][0])


def test_backtest_reports_30_net_bps_after_20_bps_cost() -> None:
    candles = _candles(8)
    candles.loc[1, "high"] = 100.5
    candles.loc[1, "low"] = 100.0
    predictions = pd.DataFrame(
        {
            "timestamp": [candles.loc[0, "timestamp"]],
            "symbol": ["BTCUSDT"],
            "accepted": [True],
            "policy_index": [0],
            "target_probability": [0.8],
            "stop_probability": [0.1],
            "timeout_probability": [0.1],
            "expected_net_bps": [20.0],
            "conservative_score_bps": [18.0],
            "net_target_bps": [30],
            "gross_stop_bps": [20],
            "horizon_bars": [3],
        }
    )

    summary, trades = backtest_dynamic_predictions(predictions, {"BTCUSDT": candles})

    assert summary["trades"] == 1
    assert trades.iloc[0]["net_bps"] == pytest.approx(30.0)
    assert summary["wins_at_least_30bps"] == 1
    assert summary["fees_bps_total"] == 20.0

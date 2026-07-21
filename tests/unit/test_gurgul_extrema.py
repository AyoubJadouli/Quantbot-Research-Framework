from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import LogisticRegression

from quantbot.research.gurgul_extrema import (
    FEATURE_NAMES,
    DailyExtremaNet,
    PredictionSlice,
    RobustFeatureScaler,
    build_daily_features,
    build_next_day_extrema_targets,
    make_daily_samples,
    purged_training_rows,
    simulate_paired_strategy,
)
from scripts.run_gurgul_paired_extrema import FittedTargetModel, _save_model


def _candles(rows: int = 140) -> pd.DataFrame:
    timestamp = pd.date_range("2025-01-01", periods=rows, freq="1D", tz="UTC")
    close = 100.0 + np.sin(np.arange(rows) / 5.0) + np.arange(rows) * 0.02
    open_ = close - 0.1
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "symbol": "BTCUSDT",
            "open": open_,
            "high": close + 0.5,
            "low": open_ - 0.5,
            "close": close,
            "volume": 1000.0 + np.arange(rows),
            "quote_volume": (1000.0 + np.arange(rows)) * close,
            "trade_count": 100 + np.arange(rows) % 20,
            "taker_base": (1000.0 + np.arange(rows)) * 0.52,
            "taker_quote": (1000.0 + np.arange(rows)) * close * 0.52,
        }
    )


def test_daily_features_are_causal() -> None:
    original = _candles()
    changed = original.copy()
    changed.loc[100:, ["open", "high", "low", "close", "volume"]] *= 4.0
    first = build_daily_features(original)
    second = build_daily_features(changed)
    assert first.shape == (140, len(FEATURE_NAMES))
    np.testing.assert_allclose(first[:100], second[:100], rtol=0.0, atol=0.0)


def test_target_predicts_next_day_centered_minimum_and_maximum() -> None:
    frame = _candles(9)
    frame.loc[:, "open"] = [5.0, 4.0, 1.0, 4.0, 8.0, 10.0, 8.0, 7.0, 6.0]
    minimum, maximum, valid, maturity = build_next_day_extrema_targets(frame, 1)
    assert bool(minimum[1])  # decision on day 1 predicts the day-2 trough
    assert bool(maximum[4])  # decision on day 4 predicts the day-5 peak
    assert valid[1] and valid[4]
    assert maturity[1] == 3
    assert maturity[4] == 6
    assert not minimum[2]
    assert not maximum[5]


def test_training_rows_require_full_target_horizon_before_boundary() -> None:
    frame = _candles(20)
    sample = make_daily_samples("BTCUSDT", frame, window_days=2)
    before = frame.loc[10, "timestamp"]
    rows = purged_training_rows(sample, before=before, sequence_days=3)
    assert len(rows) > 0
    assert all(
        sample.timestamps[sample.maturity_rows[row]] < before.tz_localize(None).to_datetime64()
        for row in rows
    )


def test_strategy_buys_and_sells_at_next_open_with_two_sided_cost() -> None:
    frame = _candles(8)
    frame.loc[:, "open"] = [90.0, 100.0, 105.0, 110.0, 108.0, 107.0, 106.0, 106.0]
    sample = make_daily_samples("BTCUSDT", frame, window_days=1)
    rows = np.asarray([0, 1, 2, 3, 4, 5], dtype="int64")
    prediction = PredictionSlice(
        sample=sample,
        rows=rows,
        minimum_scores=np.asarray([0.9, 0.1, 0.1, 0.1, 0.1, 0.1]),
        maximum_scores=np.asarray([0.1, 0.1, 0.9, 0.1, 0.1, 0.1]),
    )
    result = simulate_paired_strategy(
        {"BTCUSDT": prediction},
        execution_start=frame.loc[1, "timestamp"],
        execution_end=frame.loc[7, "timestamp"],
        threshold=0.5,
        round_trip_cost_bps=20.0,
    )
    expected = 100.0 * 0.999 / 100.0 * 110.0 * 0.999
    assert result.summary["final_equity"] == pytest.approx(expected)
    assert result.summary["completed_cycles"] == 1
    assert result.events["action"].tolist() == ["BUY", "SELL"]
    assert result.events["price"].tolist() == [100.0, 110.0]


def test_conflict_holds_state_and_maximum_cannot_sell_without_inventory() -> None:
    frame = _candles(7)
    sample = make_daily_samples("BTCUSDT", frame, window_days=1)
    rows = np.asarray([0, 1, 2, 3, 4], dtype="int64")
    prediction = PredictionSlice(
        sample=sample,
        rows=rows,
        minimum_scores=np.asarray([0.9, 0.1, 0.1, 0.1, 0.1]),
        maximum_scores=np.asarray([0.9, 0.9, 0.1, 0.1, 0.1]),
    )
    result = simulate_paired_strategy(
        {"BTCUSDT": prediction},
        execution_start=frame.loc[1, "timestamp"],
        execution_end=frame.loc[6, "timestamp"],
        threshold=0.5,
        round_trip_cost_bps=31.0,
    )
    assert result.summary["conflicts"] == 1
    assert result.summary["completed_cycles"] == 0
    assert result.summary["final_equity"] == pytest.approx(100.0)
    assert result.events.empty


@pytest.mark.parametrize("kind", ["lstm", "tft_proxy"])
def test_daily_sequence_models_return_finite_logits(kind: str) -> None:
    model = DailyExtremaNet(
        kind=kind,  # type: ignore[arg-type]
        input_size=len(FEATURE_NAMES),
        hidden_size=24,
        dropout=0.0,
    )
    logits = model(torch.randn(5, 14, len(FEATURE_NAMES)))
    assert logits.shape == (5,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])
    )
    loss.backward()
    assert torch.isfinite(loss)


def test_sklearn_checkpoint_is_portable_and_fail_closed(tmp_path: Path) -> None:
    estimator = LogisticRegression().fit(
        np.asarray([[0.0], [1.0], [2.0], [3.0]]),
        np.asarray([0, 0, 1, 1]),
    )
    scaler = RobustFeatureScaler(
        median=np.zeros(len(FEATURE_NAMES), dtype="float32"),
        scale=np.ones(len(FEATURE_NAMES), dtype="float32"),
    )
    model = FittedTargetModel(
        family="logistic", estimator=estimator, scaler=scaler, sequence_days=14
    )
    checkpoint = tmp_path / "BTCUSDT-minimum"
    _save_model(model, checkpoint, symbol="BTCUSDT", target="minimum")

    payload = joblib.load(checkpoint.with_suffix(".joblib"))
    assert payload["family"] == "logistic"
    assert payload["symbol"] == "BTCUSDT"
    assert payload["target"] == "minimum"
    assert payload["trade_authorized"] is False
    assert payload["deployment_ready"] is False
    assert payload["operational_action"] == "NO_TRADE"

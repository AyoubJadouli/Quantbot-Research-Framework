from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from quantbot.ml.local_minima_campaign import (
    BASE_FEATURES,
    PolicySpec,
    SampleRefs,
    SequenceBottomModel,
    WindowSpec,
    balanced_training_refs,
    build_causal_features,
    build_targets,
    make_symbol_samples,
    multitask_loss,
    simulate_policy,
    split_refs,
)


def _candles(rows: int = 120) -> pd.DataFrame:
    timestamp = pd.date_range("2026-01-01", periods=rows, freq="5min", tz="UTC")
    close = 100.0 + np.sin(np.arange(rows) / 7.0) + np.arange(rows) * 0.001
    open_ = close - 0.02
    high = np.maximum(open_, close) + 0.10
    low = np.minimum(open_, close) - 0.10
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "symbol": "BTCUSDT",
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1000.0 + np.arange(rows),
            "quote_volume": (1000.0 + np.arange(rows)) * close,
            "trade_count": 100 + np.arange(rows) % 20,
            "taker_base": (1000.0 + np.arange(rows)) * 0.52,
            "taker_quote": (1000.0 + np.arange(rows)) * close * 0.52,
        }
    )


def test_features_are_causal() -> None:
    original = _candles()
    changed = original.copy()
    changed.loc[80:, ["open", "high", "low", "close"]] *= 5.0
    first, first_tabular, _ = build_causal_features(original)
    second, second_tabular, _ = build_causal_features(changed)
    np.testing.assert_allclose(first[:80], second[:80], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(first_tabular[:80], second_tabular[:80], rtol=0.0, atol=0.0)


def test_centered_minimum_label_and_stop_first_policy() -> None:
    frame = _candles(30)
    frame.loc[:, ["open", "high", "low", "close"]] = 100.0
    frame.loc[10, "low"] = 90.0
    frame.loc[11, "open"] = 100.0
    frame.loc[11, "low"] = 98.0
    frame.loc[11, "high"] = 102.0
    labels, gross, net, exit_rows, reasons = build_targets(
        frame,
        WindowSpec(bars=2, rebound_bps=40.0),
        PolicySpec(take_profit_bps=60.0, stop_loss_bps=50.0, round_trip_cost_bps=31.0),
    )
    assert bool(labels[10])
    assert gross[10] == pytest.approx(-50.0)
    assert net[10] == pytest.approx(-81.0)
    assert exit_rows[10] == 11
    assert reasons[10] == "stop"


def test_split_purges_labels_whose_exit_crosses_boundary() -> None:
    frame = _candles(100)
    samples = [
        make_symbol_samples(
            "BTCUSDT",
            frame,
            WindowSpec(bars=6, rebound_bps=0.0),
            PolicySpec(),
        )
    ]
    end = frame.loc[80, "timestamp"]
    refs = split_refs(
        samples,
        start=frame.loc[50, "timestamp"],
        end=end,
        lookback=12,
    )
    assert len(refs) > 0
    assert all(
        samples[0].timestamps[samples[0].exit_rows[row]] < end.to_datetime64()
        for row in refs.rows
    )


def test_one_slot_policy_uses_highest_score_and_skips_overlap() -> None:
    first_frame = _candles(50)
    second_frame = _candles(50)
    second_frame["symbol"] = "ETHUSDT"
    window = WindowSpec(bars=2, rebound_bps=0.0)
    policy = PolicySpec()
    samples = [
        make_symbol_samples("BTCUSDT", first_frame, window, policy),
        make_symbol_samples("ETHUSDT", second_frame, window, policy),
    ]
    refs = SampleRefs(
        symbol_ids=np.asarray([0, 1, 0], dtype="int16"),
        rows=np.asarray([20, 20, 21], dtype="int64"),
    )
    summary, trades = simulate_policy(
        samples,
        refs,
        np.asarray([0.6, 0.9, 0.8]),
        0.5,
        cost_bps=31.0,
    )
    assert summary["trades"] == 1
    assert trades.iloc[0]["symbol"] == "ETHUSDT"


def test_balanced_training_cap_preserves_negative_ratio() -> None:
    frame = _candles(300)
    samples = [
        make_symbol_samples(
            "BTCUSDT", frame, WindowSpec(bars=2, rebound_bps=0.0), PolicySpec()
        )
    ]
    refs = SampleRefs(
        symbol_ids=np.zeros(200, dtype="int16"),
        rows=np.arange(50, 250, dtype="int64"),
    )
    samples[0].labels[50:150] = True
    samples[0].labels[150:250] = False
    selected = balanced_training_refs(
        samples,
        refs,
        negative_ratio=4,
        maximum_rows=50,
        seed=7,
    )
    labels = samples[0].labels[selected.rows]
    assert len(selected) == 50
    assert labels.sum() == 10
    assert (~labels).sum() == 40


@pytest.mark.parametrize(
    "kind", ["cnn", "gru", "lstm", "transformer", "cnn_gru", "attention_cnn_lstm"]
)
def test_sequence_models_and_multitask_loss_are_finite(kind: str) -> None:
    model = SequenceBottomModel(
        kind=kind,  # type: ignore[arg-type]
        input_size=len(BASE_FEATURES),
        hidden_size=16,
        lookback=24,
        dropout=0.0,
    )
    output = model(torch.randn(4, 24, len(BASE_FEATURES)))
    assert output["event_logit"].shape == (4,)
    assert output["net"].shape == (4,)
    assert output["representation"].shape == (4, 16)
    loss = multitask_loss(
        output,
        torch.tensor([0.0, 1.0, 0.0, 1.0]),
        torch.tensor([-0.5, 0.4, -0.2, 0.6]),
        positive_weight=1.0,
        focal=kind == "attention_cnn_lstm",
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from quantbot.ml.hierarchical_extrema_lstm import (
    SELECTOR_CURRENT_FEATURES,
    SELECTOR_LAG_SOURCES,
    ExtremaLSTMConfig,
    ExtremaTimingLSTM,
    build_causal_features,
    build_selector_feature_frame,
    exact_net_bps,
    extrema_labels_at_anchors,
    fit_pair_selector,
    fit_robust_scaler,
    predict_pair_selector,
    schedule_daily_trade,
)


def _candles(rows: int = 600) -> pd.DataFrame:
    timestamp = pd.date_range("2025-01-01", periods=rows, freq="1min", tz="UTC")
    trend = 100.0 + np.arange(rows, dtype=float) * 0.01
    wave = 0.2 * np.sin(np.arange(rows, dtype=float) / 11.0)
    close = trend + wave
    open_ = close - 0.02 * np.cos(np.arange(rows, dtype=float) / 7.0)
    high = np.maximum(open_, close) + 0.08
    low = np.minimum(open_, close) - 0.08
    volume = 10.0 + np.arange(rows, dtype=float) % 17
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "symbol": "BTCUSDT",
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "trade_count": 50 + np.arange(rows) % 13,
            "taker_base": volume * 0.48,
            "taker_quote": volume * close * 0.48,
        }
    )


def test_causal_features_are_invariant_to_future_changes() -> None:
    candles = _candles()
    original = build_causal_features(candles, "1m")
    changed = candles.copy()
    changed.loc[450:, ["open", "high", "low", "close"]] *= 3.0
    changed.loc[450:, ["volume", "quote_volume", "taker_base", "taker_quote"]] *= 5.0
    rebuilt = build_causal_features(changed, "1m")
    np.testing.assert_allclose(
        original.values[:450], rebuilt.values[:450], equal_nan=True, rtol=0.0, atol=0.0
    )


def test_zero_volume_candle_has_finite_neutral_taker_ratio_after_warmup() -> None:
    candles = _candles()
    candles.loc[500, ["volume", "quote_volume", "taker_base", "taker_quote"]] = 0.0
    features = build_causal_features(candles, "1m")
    column = features.names.index("taker_buy_ratio")
    assert features.values[500, column] == 0.0


def test_flat_price_window_has_finite_neutral_bollinger_zscore() -> None:
    candles = _candles()
    candles.loc[450:500, ["open", "high", "low", "close"]] = 125.0
    features = build_causal_features(candles, "1m")
    column = features.names.index("bollinger_z_20")
    assert features.values[500, column] == 0.0


def test_hourly_ordered_high_target_cannot_precede_low() -> None:
    lows = np.asarray([9.0, 8.0, 5.0, 7.0, 7.5, 8.0])
    highs = np.asarray([10.0, 20.0, 6.0, 7.5, 12.0, 11.0])
    labels = extrema_labels_at_anchors(
        highs,
        lows,
        np.asarray([0]),
        horizon=6,
        timing_classes=6,
        ordered_high_after_low=True,
    )
    assert labels.low_offset.tolist() == [2]
    assert labels.high_offset.tolist() == [4]
    assert bool(np.all(labels.high_offset >= labels.low_offset))


def test_scaler_ignores_rows_outside_fit_mask() -> None:
    values = np.arange(120, dtype=np.float32).reshape(40, 3)
    mask = np.arange(40) < 20
    first = fit_robust_scaler(values, mask)
    changed = values.copy()
    changed[20:] += 1_000_000.0
    second = fit_robust_scaler(changed, mask)
    np.testing.assert_array_equal(first.median, second.median)
    np.testing.assert_array_equal(first.scale, second.scale)


def test_late_predictions_still_schedule_one_ordered_same_day_cycle() -> None:
    schedule = schedule_daily_trade(
        predicted_low_hour=23,
        predicted_high_hour=23,
        predicted_low_minute_bucket=11,
        predicted_high_minute_bucket=11,
    )
    assert schedule.low_anchor_hour == 20
    assert schedule.high_anchor_hour == 22
    assert schedule.entry_minute == 21 * 60 + 55
    assert schedule.exit_minute == 23 * 60 + 55
    assert schedule.entry_minute < schedule.exit_minute < 24 * 60
    assert schedule.low_hour_was_capped
    assert schedule.high_hour_was_capped


def test_exact_fee_accounting_is_multiplicative() -> None:
    expected = 10_000.0 * (1.01 * (1.0 - 0.00155) ** 2 - 1.0)
    assert exact_net_bps(100.0, 101.0, 31.0) == expected


def _selector_candidates() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    symbols = ("AAAUSDT", "BBBUSDT")
    for day in range(8):
        for pair, symbol in enumerate(symbols):
            row: dict[str, object] = {
                "date": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=day),
                "symbol": symbol,
            }
            row.update(
                {
                    name: float(day + pair + index / 100.0)
                    for index, name in enumerate(SELECTOR_CURRENT_FEATURES)
                }
            )
            row.update(
                {
                    "net_bps_31": float((1 if pair == day % 2 else -1) * (20 + day)),
                    "win_31": int(pair == day % 2),
                    "good_outcome": int(pair == day % 2),
                    "hour_low_abs_error": float(pair + 1),
                    "hour_high_abs_error": float(pair + 2),
                    "minute_low_bucket_abs_error": float(pair),
                    "minute_high_bucket_abs_error": float(pair + 1),
                    "holding_minutes": float(60 + day),
                }
            )
            assert set(SELECTOR_LAG_SOURCES).issubset(row)
            rows.append(row)
    return pd.DataFrame(rows)


def test_selector_uses_current_hourly_and_strictly_lagged_outcomes() -> None:
    candidates = _selector_candidates()
    features, names = build_selector_feature_frame(
        candidates, ("AAAUSDT", "BBBUSDT")
    )
    assert not any("minute_pred" in name for name in names)
    assert "net_bps_31" not in names
    aaa = candidates.sort_values(["date", "symbol"]).reset_index(drop=True)
    aaa_indices = aaa.index[aaa["symbol"] == "AAAUSDT"].to_numpy()
    assert features.loc[aaa_indices[0], "lag_net_bps_31_mean_7d"] == 0.0
    assert (
        features.loc[aaa_indices[1], "lag_net_bps_31_mean_7d"]
        == aaa.loc[aaa_indices[0], "net_bps_31"]
    )

    regressor, classifier = fit_pair_selector(
        features,
        candidates.sort_values(["date", "symbol"])["net_bps_31"].to_numpy(),
        candidates.sort_values(["date", "symbol"])["good_outcome"].to_numpy(),
        trees=10,
        minimum_leaf_rows=1,
        maximum_features=1.0,
        random_state=7,
    )
    prediction = predict_pair_selector(regressor, classifier, features)
    assert prediction.score.shape == (len(features),)
    assert bool(np.isfinite(prediction.score).all())

    no_calendar, no_calendar_names = build_selector_feature_frame(
        candidates, ("AAAUSDT", "BBBUSDT"), include_calendar_features=False
    )
    assert "calendar_sin" not in no_calendar_names
    assert "calendar_cos" not in no_calendar_names
    assert len(no_calendar) == len(candidates)


def test_selector_features_restore_arbitrary_input_row_order() -> None:
    candidates = _selector_candidates().sample(frac=1.0, random_state=13).reset_index(drop=True)
    features, _ = build_selector_feature_frame(
        candidates, ("BBBUSDT", "AAAUSDT"), include_calendar_features=False
    )
    np.testing.assert_array_equal(
        features["hour_pred_low"].to_numpy(),
        candidates["hour_pred_low"].to_numpy(dtype=float),
    )
    for symbol in ("AAAUSDT", "BBBUSDT"):
        positions = candidates.index[candidates["symbol"] == symbol]
        ordered = candidates.loc[positions].sort_values("date")
        second_original_position = int(ordered.index[1])
        first_net = float(ordered.iloc[0]["net_bps_31"])
        assert (
            features.loc[second_original_position, "lag_net_bps_31_mean_7d"]
            == first_net
        )


def test_lstm_output_shapes_match_timing_classes() -> None:
    config = ExtremaLSTMConfig(feature_count=9, lookback=12, timing_classes=6)
    model = ExtremaTimingLSTM(config)
    output = model(torch.zeros((4, 12, 9), dtype=torch.float32))
    assert output["low_logits"].shape == (4, 6)
    assert output["high_logits"].shape == (4, 6)
    assert output["range_scaled"].shape == (4,)

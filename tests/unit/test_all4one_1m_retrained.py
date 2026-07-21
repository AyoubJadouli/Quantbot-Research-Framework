from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.train_all4one_1m_retrained_walkforward import (
    FEATURE_COLUMNS,
    RetrainConfig,
    _add_cross_pair_features,
    _add_symbol_indicators,
    _first_touch_labels,
    _select_candidates,
)


def _frame(symbol: str, seed: int, rows: int = 2_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="min", tz="UTC")
    returns = rng.normal(0.0, 0.0008, rows)
    close = 100.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": symbol,
            "open": close * (1.0 - 0.0001),
            "high": close * (1.0 + 0.0015),
            "low": close * (1.0 - 0.0015),
            "close": close,
            "volume": rng.uniform(100.0, 200.0, rows),
        }
    )


def test_1m_features_are_indicator_only_and_labels_are_execution_consistent() -> None:
    config = RetrainConfig(horizon_minutes=30)
    enriched = _first_touch_labels(_add_symbol_indicators(_frame("BTCUSDT", 1)), config)
    assert all("future" not in name for name in FEATURE_COLUMNS)
    assert "good_trade" not in FEATURE_COLUMNS
    assert "realized_label_net_bps" not in FEATURE_COLUMNS
    assert enriched["label_valid"].iloc[-1] is False or not bool(enriched["label_valid"].iloc[-1])
    assert enriched.loc[enriched["label_valid"], "label_end"].notna().all()
    assert enriched.loc[enriched["label_valid"], "realized_label_net_bps"].notna().all()


def test_cross_pair_rank_features_are_present_without_future_columns() -> None:
    frames = [_add_symbol_indicators(_frame(symbol, seed)) for seed, symbol in enumerate(("BTCUSDT", "ETHUSDT"), 1)]
    combined = _add_cross_pair_features(pd.concat(frames, ignore_index=True))
    for column in ("ret_60_rank", "ret_240_rank", "volume_z_240_rank", "dist_low_240_rank", "market_breadth_60"):
        assert column in combined.columns
    assert combined["market_breadth_60"].between(0.0, 1.0).all()


def test_forced_daily_mode_falls_back_to_one_candidate_per_day() -> None:
    base = pd.Timestamp("2026-01-01", tz="UTC")
    rows = []
    for day in range(2):
        for minute in (120, 180):
            rows.append(
                {
                    "timestamp": base + pd.Timedelta(days=day, minutes=minute),
                    "symbol": "BTCUSDT",
                    "good_trade_probability": 0.25 + 0.1 * (minute == 180),
                    "dist_low_240_bps": 500.0,
                }
            )
    predictions = pd.DataFrame(rows)
    selected = _select_candidates(predictions, 0.80, RetrainConfig(), True)
    assert len(selected) == 2
    assert selected["timestamp"].dt.floor("D").nunique() == 2


def test_forced_daily_mode_does_not_scan_future_candles_for_entry_time() -> None:
    base = pd.Timestamp("2026-01-01", tz="UTC")
    predictions = pd.DataFrame(
        [
            {"timestamp": base + pd.Timedelta(hours=3), "symbol": "BTCUSDT", "good_trade_probability": 0.80, "dist_low_240_bps": 0.0},
            {"timestamp": base + pd.Timedelta(hours=20), "symbol": "ETHUSDT", "good_trade_probability": 0.99, "dist_low_240_bps": 0.0},
        ]
    )
    selected = _select_candidates(predictions, 0.50, RetrainConfig(), True)
    assert selected.iloc[0]["timestamp"] == base + pd.Timedelta(hours=3)
    assert selected.iloc[0]["symbol"] == "BTCUSDT"


def test_first_touch_label_keeps_no_touch_outcome_as_timeout() -> None:
    timestamps = pd.date_range("2026-01-01", periods=20, freq="min", tz="UTC")
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": "BTCUSDT",
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 1.0,
        }
    )
    labeled = _first_touch_labels(frame, RetrainConfig(horizon_minutes=5),)
    valid = labeled[labeled["label_valid"]]
    assert not valid["stop_first"].any()
    assert (valid["realized_label_net_bps"] == -20.0).all()

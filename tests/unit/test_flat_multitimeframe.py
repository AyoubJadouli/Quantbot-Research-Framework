from __future__ import annotations

import numpy as np
import pandas as pd

from quantbot.research.chronos_edge import ChronosEdgeConfig
from quantbot.research.flat_multitimeframe import (
    FlatMultiTimeframeConfig,
    _completed_bars,
    flat_feature_columns,
)


def _minutes(count: int = 120) -> pd.DataFrame:
    timestamp = pd.date_range("2026-01-01", periods=count, freq="1min", tz="UTC")
    close = 100.0 + np.arange(count) / 100.0
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "open": close - 0.01,
            "high": close + 0.02,
            "low": close - 0.02,
            "close": close,
            "volume": np.arange(count) + 10.0,
        }
    )


def test_completed_five_minute_bar_uses_only_minutes_ending_at_boundary() -> None:
    bars = _completed_bars(_minutes(10), "5min", 1.0)
    first = bars.iloc[0]
    assert bars.index[0] == pd.Timestamp("2026-01-01T00:05:00Z")
    assert first["open"] == 99.99
    assert first["close"] == 100.04
    assert first["samples"] == 5


def test_future_minute_does_not_change_completed_bar() -> None:
    original = _minutes(10)
    changed = original.copy()
    changed.loc[changed["timestamp"] >= pd.Timestamp("2026-01-01T00:05:00Z"), "close"] = 999.0
    left = _completed_bars(original, "5min", 1.0).iloc[0]
    right = _completed_bars(changed, "5min", 1.0).iloc[0]
    assert left["close"] == right["close"]


def test_flat_schema_contains_five_lags_for_every_timeframe() -> None:
    config = FlatMultiTimeframeConfig()
    columns = flat_feature_columns(config)
    assert len(columns) == 420
    assert "1m_lag5_close_distance_bps" in columns
    assert "7d_lag5_volume_z_20" in columns
    assert not any("future" in column for column in columns)
    assert ChronosEdgeConfig().minimum_gross_win_bps == 40.0

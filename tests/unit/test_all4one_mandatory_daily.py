from __future__ import annotations

import pandas as pd

from scripts.optimize_all4one_1m_mandatory_daily import _simulate
from scripts.train_all4one_1m_retrained_walkforward import RetrainConfig


def test_mandatory_daily_simulator_selects_one_symbol_per_day() -> None:
    base = pd.Timestamp("2026-01-01", tz="UTC")
    predictions = pd.DataFrame(
        [
            {"timestamp": base + pd.Timedelta(hours=20), "symbol": "BTCUSDT", "good_trade_probability": 0.9, "entry_price": 100.0, "label_end": base + pd.Timedelta(hours=21)},
            {"timestamp": base + pd.Timedelta(hours=20), "symbol": "ETHUSDT", "good_trade_probability": 0.8, "entry_price": 100.0, "label_end": base + pd.Timedelta(hours=21)},
        ]
    )
    timestamps = pd.date_range(base, periods=1_500, freq="min", tz="UTC")
    raw = pd.DataFrame({"timestamp": timestamps, "symbol": "BTCUSDT", "open": 100.0, "high": 100.2, "low": 99.9, "close": 100.1, "volume": 1.0})
    raw = pd.concat([raw, raw.assign(symbol="ETHUSDT")], ignore_index=True)
    result, trades = _simulate(predictions, raw, RetrainConfig(horizon_minutes=60), 20.0)
    assert result["fills"] == 1
    assert result["trade_days"] == 1
    assert trades.iloc[0]["symbol"] == "BTCUSDT"

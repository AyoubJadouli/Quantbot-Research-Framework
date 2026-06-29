from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.research.dip_peak import DipPeakConfig, run_dip_peak_research


def _write_hourly_candles(path: Path, symbol: str, seed: int, rows: int = 4_800) -> None:
    start_ms = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    open_ms = start_ms + np.arange(rows, dtype="int64") * 3_600_000
    t = np.arange(rows, dtype=float)
    cycle = np.sin(t / 18.0 + seed)
    slow = np.sin(t / 240.0 + seed * 0.5)
    close = 100 + seed * 5 + slow * 4 + cycle * 1.8 + t * 0.002
    high = close + 0.45 + np.maximum(cycle, 0) * 0.25
    low = close - 0.45 - np.maximum(-cycle, 0) * 0.25
    open_price = close - np.cos(t / 12.0) * 0.15
    volume = 1000 + seed * 50 + np.abs(cycle) * 900
    candles = pd.DataFrame(
        {
            "open_time": open_ms,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "close_time": open_ms + 3_599_999,
            "quote_volume": volume * close,
            "trade_count": 1,
            "taker_buy_base_volume": volume / 2,
            "taker_buy_quote_volume": volume * close / 2,
            "ignore": 0,
        }
    )
    candles.to_csv(path / f"{symbol}_1h.csv.gz", index=False)


def test_dip_peak_research_writes_models_and_validation(tmp_path: Path) -> None:
    candle_dir = tmp_path / "candles"
    candle_dir.mkdir()
    _write_hourly_candles(candle_dir, "AAAUSDT", 1)
    _write_hourly_candles(candle_dir, "BBBUSDT", 2)

    summary = run_dip_peak_research(
        candle_dir=candle_dir,
        out_dir=tmp_path / "out",
        config=DipPeakConfig(
            train_months=4,
            validation_months=1,
            calibration_months=1,
            max_position_24h=0.8,
            max_confirmed_position_24h=0.8,
            min_success_net_bps=10,
        ),
    )

    assert summary["strategy"] == "cross_pair_dip_peak_ml"
    assert summary["dataset"]["train_rows"] > 0
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "validation_predictions.csv").exists()
    assert (tmp_path / "out" / "validation_trades.csv").exists()
    assert (tmp_path / "out" / "models" / "entry_classifier.joblib").exists()

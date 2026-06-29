from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.research.dip_peak_15m import DipPeak15mConfig, run_dip_peak_15m_research


def _write_15m_candles(path: Path, symbol: str, seed: int, rows: int = 7_000) -> None:
    start_ms = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    open_ms = start_ms + np.arange(rows, dtype="int64") * 900_000
    t = np.arange(rows, dtype=float)
    cycle = np.sin(t / 9.0 + seed)
    slow = np.sin(t / 180.0 + seed * 0.7)
    close = 100 + seed * 4 + slow * 3.5 + cycle * 1.2 + t * 0.001
    high = close + 0.25 + np.maximum(cycle, 0) * 0.18
    low = close - 0.25 - np.maximum(-cycle, 0) * 0.18
    open_price = close - np.cos(t / 5.0) * 0.08
    volume = 1000 + seed * 40 + np.abs(cycle) * 700
    candles = pd.DataFrame(
        {
            "open_time": open_ms,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "close_time": open_ms + 899_999,
            "quote_volume": volume * close,
            "trade_count": 1,
            "taker_buy_base_volume": volume / 2,
            "taker_buy_quote_volume": volume * close / 2,
            "ignore": 0,
        }
    )
    candles.to_csv(path / f"{symbol}_15m.csv.gz", index=False)


def test_dip_peak_15m_research_writes_artifacts(tmp_path: Path) -> None:
    candle_dir = tmp_path / "candles"
    candle_dir.mkdir()
    _write_15m_candles(candle_dir, "AAAUSDT", 1)
    _write_15m_candles(candle_dir, "BBBUSDT", 2)

    summary = run_dip_peak_15m_research(
        candle_dir=candle_dir,
        out_dir=tmp_path / "out",
        config=DipPeak15mConfig(
            train_months=1.2,
            validation_months=0.4,
            calibration_months=0.3,
            max_position_4h=0.8,
            max_confirmed_position_4h=0.8,
            min_success_net_bps=5,
            min_exit_net_bps=10,
        ),
    )

    assert summary["strategy"] == "cross_pair_15m_4h_dip_6h_peak_8h_timeout_ml"
    assert summary["dataset"]["train_rows"] > 0
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "validation_predictions.csv").exists()
    assert (tmp_path / "out" / "validation_trades.csv").exists()
    assert (tmp_path / "out" / "models" / "entry_classifier.joblib").exists()

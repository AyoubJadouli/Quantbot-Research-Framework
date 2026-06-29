from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.research.all4one import All4OneConfig, build_all4one_dataset, run_all4one_research


def _write_5m_candles(path: Path, symbol: str, seed: int, rows: int = 7_500) -> None:
    start_ms = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    open_ms = start_ms + np.arange(rows, dtype="int64") * 300_000
    t = np.arange(rows, dtype=float)
    slow = np.sin(t / 120.0 + seed * 0.5)
    fast = np.sin(t / 11.0 + seed)
    dip = -np.maximum(np.sin(t / 55.0 + seed * 0.3), 0.0) * 1.6
    drift = t * 0.0007
    close = 100.0 + seed * 4.0 + slow * 2.2 + fast * 0.45 + dip + drift
    high = close + 0.22 + np.maximum(fast, 0.0) * 0.12
    low = close - 0.22 - np.maximum(-fast, 0.0) * 0.12
    open_price = close - np.cos(t / 7.0) * 0.05
    volume = 1500.0 + seed * 80.0 + np.abs(fast) * 900.0 + np.maximum(-dip, 0.0) * 700.0
    candles = pd.DataFrame(
        {
            "open_time": open_ms,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "close_time": open_ms + 299_999,
            "quote_volume": volume * close,
            "trade_count": 1,
            "taker_buy_base_volume": volume / 2,
            "taker_buy_quote_volume": volume * close / 2,
            "ignore": 0,
        }
    )
    candles.to_csv(path / f"{symbol}_5m.csv.gz", index=False)


def test_all4one_research_writes_models_and_plots(tmp_path: Path) -> None:
    candle_dir = tmp_path / "candles"
    candle_dir.mkdir()
    _write_5m_candles(candle_dir, "AAAUSDT", 1)
    _write_5m_candles(candle_dir, "BBBUSDT", 2)
    _write_5m_candles(candle_dir, "CCCUSDT", 3)

    summary = run_all4one_research(
        candle_dir=candle_dir,
        out_dir=tmp_path / "out",
        config=All4OneConfig(
            train_months=0.5,
            validation_months=0.12,
            calibration_months=0.1,
            max_dip_distance_bps=70.0,
            min_future_net_bps=5.0,
            min_exit_net_bps=5.0,
            max_success_drawdown_bps=350.0,
            stop_loss_bps=250.0,
            min_buy_probability_grid=(0.1,),
            min_symbol_probability_grid=(0.1,),
            min_predicted_net_bps_grid=(0.0,),
            model_max_iter=12,
            max_sell_training_entries=30,
        ),
    )

    assert summary["strategy"] == "all4one_cross_pair_5m_4h_dip_6h_peak_ml"
    assert summary["dataset"]["feature_count"] > 0
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "dataset_manifest.json").exists()
    assert (tmp_path / "out" / "validation_predictions.csv").exists()
    assert (tmp_path / "out" / "validation_trades.csv").exists()
    assert (tmp_path / "out" / "models" / "buy.joblib").exists()
    assert (tmp_path / "out" / "models" / "symbol.joblib").exists()
    assert (tmp_path / "out" / "models" / "sell_continue.joblib").exists()


def test_all4one_feature_columns_do_not_include_future_labels(tmp_path: Path) -> None:
    candle_dir = tmp_path / "candles"
    candle_dir.mkdir()
    _write_5m_candles(candle_dir, "AAAUSDT", 1, rows=1_200)
    _write_5m_candles(candle_dir, "BBBUSDT", 2, rows=1_200)
    candles = []
    for path in sorted(candle_dir.glob("*_5m.csv.gz")):
        frame = pd.read_csv(path)
        frame["timestamp"] = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True)
        frame["symbol"] = path.name.split("_", 1)[0]
        candles.append(frame[["timestamp", "symbol", "open", "high", "low", "close", "quote_volume"]])

    _, _, feature_columns = build_all4one_dataset(
        pd.concat(candles, ignore_index=True),
        All4OneConfig(),
    )

    forbidden_tokens = ("future_", "entry_success", "buy_signal", "best_symbol")
    assert feature_columns
    assert not any(token in column for column in feature_columns for token in forbidden_tokens)
    assert any("rsi_1h" in column for column in feature_columns)
    assert any("vwap_dist_4h_bps" in column for column in feature_columns)

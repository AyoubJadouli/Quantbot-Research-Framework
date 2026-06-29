from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantbot.research.volume_perturbation import (
    VolumePerturbationParams,
    VolumePerturbationSearchSpace,
    optimize_volume_perturbation_rotation,
    run_volume_perturbation_rotation,
)


def _write_candles(path: Path, *, symbol: str, seed: int) -> None:
    rows = 6_000
    start_ms = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    open_ms = start_ms + pd.Series(range(rows), dtype="int64").to_numpy() * 60_000
    trend = pd.Series(range(rows), dtype=float).to_numpy() * 0.002
    pulse = ((pd.Series(range(rows), dtype=float).to_numpy() % 180) < 30).astype(float) * (0.04 + seed * 0.001)
    close = 100.0 + seed + trend + pulse
    volume = 1000.0 + seed * 10.0 + pulse * 2500.0
    candles = pd.DataFrame(
        {
            "open_time": open_ms,
            "open": close - 0.02,
            "high": close + 0.45,
            "low": close - 0.15,
            "close": close,
            "volume": volume,
            "close_time": open_ms + 59_999,
            "quote_volume": volume * close,
            "trade_count": 1,
            "taker_buy_base_volume": volume / 2,
            "taker_buy_quote_volume": volume * close / 2,
            "ignore": 0,
        }
    )
    candles.to_csv(path / f"{symbol}_1m.csv.gz", index=False)


def test_volume_perturbation_rotation_writes_artifacts(tmp_path: Path) -> None:
    candle_dir = tmp_path / "candles"
    candle_dir.mkdir()
    _write_candles(candle_dir, symbol="AAAUSDT", seed=1)
    _write_candles(candle_dir, symbol="BBBUSDT", seed=2)

    summary = run_volume_perturbation_rotation(
        candle_dir=candle_dir,
        out_dir=tmp_path / "out",
        test_months=0.05,
        params=VolumePerturbationParams(min_rotation_score=-10, min_ret15_bps=-10, min_current_volume_z=-10),
        write_plot=False,
    )

    assert summary["strategy"] == "cross_pair_volume_perturbation_rotation"
    assert summary["symbol_count"] == 2
    assert "fills" in summary
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "rotation_trades.csv").exists()
    assert (tmp_path / "out" / "daily_selected_symbols.csv").exists()


def test_volume_perturbation_optimizer_writes_trials(tmp_path: Path) -> None:
    candle_dir = tmp_path / "candles"
    candle_dir.mkdir()
    _write_candles(candle_dir, symbol="AAAUSDT", seed=1)
    _write_candles(candle_dir, symbol="BBBUSDT", seed=2)

    summary = optimize_volume_perturbation_rotation(
        candle_dir=candle_dir,
        out_dir=tmp_path / "optimizer",
        search=VolumePerturbationSearchSpace(
            volume_weights=(1.0,),
            perturbation_weights=(1.0,),
            min_rotation_scores=(-10.0,),
            target_gross_bps=(30.0,),
            stop_loss_bps=(80.0,),
            min_ret15_bps=(-10.0,),
            min_current_volume_z=(-10.0,),
        ),
        folds=2,
        min_fills=1,
        write_plot=False,
    )

    assert summary["trial_count"] >= 1
    assert "selected" in summary
    assert (tmp_path / "optimizer" / "optimizer_trials.csv").exists()
    assert (tmp_path / "optimizer" / "selected_trades.csv").exists()

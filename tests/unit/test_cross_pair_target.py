from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantbot.adapters.synthetic.generator import generate_events, write_events
from quantbot.research.cross_pair_target import optimize_cross_pair_target


def test_cross_pair_target_optimizer_writes_trials(tmp_path: Path) -> None:
    replay_dir = tmp_path / "replays"
    replay_dir.mkdir()
    write_events(generate_events(symbol="AAAUSDT", seed=31, n=900), replay_dir / "AAAUSDT_1m.jsonl.gz")
    write_events(generate_events(symbol="BBBUSDT", seed=32, n=900), replay_dir / "BBBUSDT_1m.jsonl.gz")

    summary = optimize_cross_pair_target(
        replay_dir=replay_dir,
        out_dir=tmp_path / "out",
        test_months=0.01,
        target_gross_bps=30.0,
        roundtrip_fee_bps=20.0,
        max_hold_minutes=60,
    )

    assert summary["symbol_count"] == 2
    assert "selected" in summary
    assert (tmp_path / "out" / "cross_pair_target_trials.csv").exists()
    assert (tmp_path / "out" / "selected_trades.json").exists()


def test_cross_pair_target_optimizer_reads_compact_candles(tmp_path: Path) -> None:
    candle_dir = tmp_path / "candles"
    candle_dir.mkdir()
    for symbol, seed in {"AAAUSDT": 41, "BBBUSDT": 42}.items():
        timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=900, freq="min")
        base = 100.0 + (seed - 40)
        close = base + pd.Series(range(900), dtype=float) * 0.01 + (pd.Series(range(900), dtype=float) % 90) * 0.015
        close_values = close.to_numpy()
        start_ms = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
        open_ms = start_ms + pd.Series(range(900), dtype="int64").to_numpy() * 60_000
        candles = pd.DataFrame(
            {
                "open_time": open_ms,
                "open": close_values - 0.02,
                "high": close_values + 0.30,
                "low": close_values - 0.10,
                "close": close_values,
                "volume": 1000 + seed,
                "close_time": open_ms + 59_999,
                "quote_volume": (1000 + seed) * close_values,
                "trade_count": 1,
                "taker_buy_base_volume": (1000 + seed) / 2,
                "taker_buy_quote_volume": (1000 + seed) * close_values / 2,
                "ignore": 0,
            }
        )
        candles.to_csv(candle_dir / f"{symbol}_1m.csv.gz", index=False)

    summary = optimize_cross_pair_target(
        candle_dir=candle_dir,
        out_dir=tmp_path / "out_candles",
        test_months=0.01,
        target_gross_bps=30.0,
        roundtrip_fee_bps=20.0,
        max_hold_minutes=60,
    )

    assert summary["source_kind"] == "candles"
    assert summary["symbol_count"] == 2
    assert (tmp_path / "out_candles" / "cross_pair_target_trials.csv").exists()

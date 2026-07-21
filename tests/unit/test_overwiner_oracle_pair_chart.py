from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import generate_overwiner_oracle_pair_chart as chart


def _inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, tuple[str, ...]]:
    start = int(np.datetime64("2026-01-01T00:00:00", "ns").astype(np.int64))
    timestamps = start + np.arange(8, dtype=np.int64) * chart.ONE_MINUTE_NS
    symbols = ("BTCUSDT", "ETHUSDT")
    opens = np.full((8, 2), 100.0, dtype=np.float32)
    closes = np.full((8, 2), 100.0, dtype=np.float32)
    opens[1, 0] = 100.0
    closes[3, 0] = 101.0
    opens[5, 1] = 200.0
    closes[7, 1] = 202.0
    trades = pd.DataFrame(
        {
            "signal_index": [0, 4],
            "exit_index": [3, 7],
            "signal_time_ns": [timestamps[0], timestamps[4]],
            "entry_time_ns": [timestamps[1], timestamps[5]],
            "exit_time_ns": [timestamps[3], timestamps[7]],
            "symbol_id": [0, 1],
            "symbol": ["BTCUSDT", "ETHUSDT"],
            "holding_minutes": [3, 3],
            "net_bps": [79.0, 79.0],
        }
    )
    return timestamps, opens, closes, trades, symbols


def test_prepare_chart_prices_buy_at_open_and_sell_at_close() -> None:
    timestamps, opens, closes, trades, symbols = _inputs()

    result = chart._prepare_chart_data(
        timestamps,
        opens,
        closes,
        trades,
        symbols,
        window_start_ns=int(timestamps[0]),
        window_end_ns=int(timestamps[-1] + chart.ONE_MINUTE_NS),
        round_trip_cost_bps=21.0,
    )

    assert result.start_index == 0
    assert result.trades["entry_open"].tolist() == [100.0, 200.0]
    assert result.trades["exit_close"].tolist() == [101.0, 202.0]
    assert result.trades["reconstructed_net_bps"].tolist() == pytest.approx(
        [79.0, 79.0]
    )
    assert result.maximum_net_reconstruction_error_bps == pytest.approx(0.0)


def test_prepare_chart_rejects_signal_time_used_as_buy_time() -> None:
    timestamps, opens, closes, trades, symbols = _inputs()
    trades.loc[0, "entry_time_ns"] = timestamps[0]

    with pytest.raises(ValueError, match="next-minute open"):
        chart._prepare_chart_data(
            timestamps,
            opens,
            closes,
            trades,
            symbols,
            window_start_ns=int(timestamps[0]),
            window_end_ns=int(timestamps[-1] + chart.ONE_MINUTE_NS),
            round_trip_cost_bps=21.0,
        )


def test_prepare_chart_rejects_return_that_does_not_match_markers() -> None:
    timestamps, opens, closes, trades, symbols = _inputs()
    trades.loc[1, "net_bps"] = 100.0

    with pytest.raises(ValueError, match="do not reconcile"):
        chart._prepare_chart_data(
            timestamps,
            opens,
            closes,
            trades,
            symbols,
            window_start_ns=int(timestamps[0]),
            window_end_ns=int(timestamps[-1] + chart.ONE_MINUTE_NS),
            round_trip_cost_bps=21.0,
        )


def test_plot_chart_writes_nonempty_png(tmp_path: Path) -> None:
    timestamps, opens, closes, trades, symbols = _inputs()
    prepared = chart._prepare_chart_data(
        timestamps,
        opens,
        closes,
        trades,
        symbols,
        window_start_ns=int(timestamps[0]),
        window_end_ns=int(timestamps[-1] + chart.ONE_MINUTE_NS),
        round_trip_cost_bps=21.0,
    )
    ten_symbols = chart.SYMBOLS
    expanded_closes = np.tile(prepared.close_prices[:, :1], (1, len(ten_symbols)))
    expanded_trades = prepared.trades.iloc[:1].copy()
    expanded_trades["symbol"] = ten_symbols[0]
    expanded = chart.PreparedChartData(
        timestamps=prepared.timestamps,
        close_prices=expanded_closes,
        trades=expanded_trades,
        symbols=ten_symbols,
        start_index=0,
        maximum_net_reconstruction_error_bps=0.0,
    )
    output = tmp_path / "chart.png"

    chart._plot_chart(expanded, output)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output.stat().st_size > 10_000

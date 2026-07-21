from __future__ import annotations

import pandas as pd
import pytest

from quantbot.research.orderbook_stability_proxy import ProxyBacktestConfig, run_proxy_backtest


def test_proxy_preserves_entry_then_target_order_and_charges_fees() -> None:
    index = pd.date_range("2026-04-01", periods=20, freq="1min", tz="UTC")
    frame = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0},
        index=index,
    )
    frame.loc[index[9], "low"] = 99.70
    frame.loc[index[10], "high"] = 100.30

    summary, trades, attempts, _ = run_proxy_backtest(
        {"BTCUSDT": frame},
        decision_start=index[0],
        decision_end=index[-1] + pd.Timedelta(minutes=1),
        config=ProxyBacktestConfig(),
    )

    assert summary["filled_buys"] == 1
    assert summary["target_exits"] == 1
    assert attempts.iloc[0]["created_at"] == index[8]
    assert trades.iloc[0]["entry_time"] == index[9]
    assert trades.iloc[0]["exit_time"] == index[10]
    assert trades.iloc[0]["gross_return_bps"] == pytest.approx(40.0)
    assert trades.iloc[0]["net_return_bps"] == pytest.approx(19.94, abs=0.02)

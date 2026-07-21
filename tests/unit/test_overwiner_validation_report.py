from __future__ import annotations

import numpy as np
import pytest

from quantbot.ml.overwiner import ONE_MINUTE_NS
from quantbot.research.overwiner_validation_report import optimize_validation_oracle


def test_validation_oracle_stays_inside_window_and_chooses_best_path() -> None:
    timestamps = np.arange(7, dtype=np.int64) * ONE_MINUTE_NS
    net = np.full((7, 3), np.nan, dtype=np.float32)
    pair = np.zeros((7, 3), dtype=np.int8)
    net[0, 1] = 100.0  # Holding two minutes blocks the stronger decision at minute one.
    net[1, 0] = 200.0
    net[2, 1] = 150.0
    net[4, 1] = 50.0
    net[5, 2] = 10_000.0  # Cannot exit beyond the bounded window and must be ignored.

    result = optimize_validation_oracle(
        timestamps, net, pair, ("BTCUSDT",), starting_cash=100.0
    )

    assert [trade.signal_index for trade in result.trades] == [1, 2, 4]
    assert [trade.exit_index for trade in result.trades] == [2, 4, 6]
    assert result.wins == 3
    assert result.final_cash == pytest.approx(100.0 * 1.02 * 1.015 * 1.005)
    assert result.trades[-1].exit_time_ns == timestamps[-1]


def test_validation_oracle_rejects_timestamp_gaps() -> None:
    timestamps = np.array([0, ONE_MINUTE_NS, 3 * ONE_MINUTE_NS], dtype=np.int64)
    targets = np.zeros((3, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="contiguous"):
        optimize_validation_oracle(timestamps, targets, targets.astype("int8"), ("BTC",))

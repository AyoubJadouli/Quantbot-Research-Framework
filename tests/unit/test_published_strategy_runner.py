from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from scripts.backtest_published_strategies import (
    EXPECTED_CAMPAIGN_ID,
    _load_config,
    _smoke_days,
    _validate_frozen_config,
    _validate_symbol_frame,
)

CONFIG = Path("config/published-strategy-comparison.research.yaml")


def test_frozen_runner_configuration_is_valid_and_rejects_cost_mutation() -> None:
    config = _load_config(CONFIG)

    assert config["campaign_id"] == EXPECTED_CAMPAIGN_ID
    assert config["operational_action"] == "NO_TRADE"
    assert config["trade_authorized"] is False

    changed = deepcopy(config)
    changed["portfolio"]["round_trip_cost_scenarios_bps"] = [20.0, 31.0, 51.0]
    with pytest.raises(ValueError, match="round-trip cost scenarios"):
        _validate_frozen_config(changed)


def test_smoke_duration_is_bounded_by_the_frozen_configuration() -> None:
    config = _load_config(CONFIG)

    assert _smoke_days(config, None) is None
    assert _smoke_days(config, 0) == 14
    assert _smoke_days(config, 1) == 1
    assert _smoke_days(config, 31) == 31
    with pytest.raises(ValueError, match="between 1 and 31"):
        _smoke_days(config, 32)


def test_source_frame_validation_requires_exact_daily_grid_and_valid_ohlc() -> None:
    dates = pd.date_range("2026-01-01", periods=3, freq="1D", tz="UTC")
    frame = pd.DataFrame(
        {
            "timestamp": dates,
            "open": [100.0, 101.0, 102.0],
            "high": [102.0, 103.0, 104.0],
            "low": [99.0, 100.0, 101.0],
            "close": [101.0, 102.0, 103.0],
            "quote_volume": [1_000.0, 1_100.0, 1_200.0],
        }
    )

    result = _validate_symbol_frame(frame, symbol="BTCUSDT", expected_dates=dates)
    assert result["rows"] == 3
    assert result["complete_daily_grid"] is True
    assert result["ohlc_valid"] is True

    missing = frame.drop(index=1).reset_index(drop=True)
    with pytest.raises(ValueError, match="coverage mismatch"):
        _validate_symbol_frame(missing, symbol="BTCUSDT", expected_dates=dates)

    invalid = frame.copy()
    invalid.loc[1, "high"] = 99.0
    with pytest.raises(ValueError, match="OHLC invariants"):
        _validate_symbol_frame(invalid, symbol="BTCUSDT", expected_dates=dates)

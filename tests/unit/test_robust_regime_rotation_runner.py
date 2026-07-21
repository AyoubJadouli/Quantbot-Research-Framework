from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from scripts.run_robust_regime_rotation import (
    EXPECTED_CAMPAIGN_ID,
    _effective_validation_end,
    _load_config,
    _smoke_months,
    _validate_frozen_config,
    _validate_symbol_frame,
)

CONFIG = Path("config/robust-regime-rotation.research.yaml")


def test_frozen_runner_config_is_valid_and_rejects_economic_mutation() -> None:
    config = _load_config(CONFIG)

    assert config["campaign_id"] == EXPECTED_CAMPAIGN_ID
    assert config["operational_action"] == "NO_TRADE"
    assert config["trade_authorized"] is False

    changed = deepcopy(config)
    changed["rotation"]["challenger"]["maximum_pair_weight"] = 0.6
    with pytest.raises(ValueError, match="sole challenger"):
        _validate_frozen_config(changed)

    changed_cost = deepcopy(config)
    changed_cost["portfolio"]["round_trip_cost_scenarios_bps"] = [20.0, 31.0, 51.0]
    with pytest.raises(ValueError, match="round-trip cost scenarios"):
        _validate_frozen_config(changed_cost)


def test_smoke_months_are_bounded_and_end_on_complete_month_boundary() -> None:
    config = _load_config(CONFIG)

    assert _smoke_months(config, None) is None
    assert _smoke_months(config, 0) == 1
    assert _smoke_months(config, 3) == 3
    with pytest.raises(ValueError, match="between 1 and 3"):
        _smoke_months(config, 4)
    assert _effective_validation_end(config, 1) == pd.Timestamp(
        "2022-11-01", tz="UTC"
    )


def test_daily_source_validation_requires_exact_grid_and_valid_ohlc() -> None:
    dates = pd.date_range("2022-01-01", periods=4, freq="1D", tz="UTC")
    frame = pd.DataFrame(
        {
            "timestamp": dates,
            "open": [100.0, 101.0, 102.0, 103.0],
            "high": [102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0],
            "close": [101.0, 102.0, 103.0, 104.0],
            "quote_volume": [1_000.0, 1_100.0, 1_200.0, 1_300.0],
        }
    )

    result = _validate_symbol_frame(frame, symbol="BTCUSDT", expected_dates=dates)
    assert result["complete_daily_grid"] is True
    assert result["ohlc_valid"] is True

    missing = frame.drop(index=1).reset_index(drop=True)
    with pytest.raises(ValueError, match="coverage mismatch"):
        _validate_symbol_frame(missing, symbol="BTCUSDT", expected_dates=dates)

    duplicate = pd.concat([frame, frame.iloc[[1]]], ignore_index=True).sort_values("timestamp")
    with pytest.raises(ValueError, match="duplicate"):
        _validate_symbol_frame(duplicate, symbol="BTCUSDT", expected_dates=dates)

    invalid = frame.copy()
    invalid.loc[2, "low"] = 106.0
    with pytest.raises(ValueError, match="OHLC invariants"):
        _validate_symbol_frame(invalid, symbol="BTCUSDT", expected_dates=dates)

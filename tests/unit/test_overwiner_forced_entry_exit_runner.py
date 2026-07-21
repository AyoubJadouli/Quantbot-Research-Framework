from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import train_overwiner_forced_entry_exit as runner

CONFIG = Path("config/overwiner-forced-entry-exit.research.yaml")


def _trades() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": "A",
                "pair_id": 0,
                "entry_open_index": 1,
                "exit_open_index": 61,
                "entry_price": 100.0,
                "gross_bps": 30.0,
                "exit_time": pd.Timestamp("2026-01-01T12:00:00Z"),
                "holding_minutes": 60,
                "timeout_minutes": 60,
                "exit_reason": "timeout",
            },
            *[
                {
                    "symbol": "B",
                    "pair_id": 1,
                    "entry_open_index": 61 + index,
                    "exit_open_index": 62 + index,
                    "entry_price": 100.0,
                    "gross_bps": 30.0,
                    "exit_time": pd.Timestamp("2026-01-02T00:00:00Z")
                    + pd.Timedelta(minutes=index),
                    "holding_minutes": 1,
                    "timeout_minutes": 5,
                    "exit_reason": "remaining_zero",
                }
                for index in range(9)
            ],
        ]
    )


def test_frozen_config_loads_and_rejects_protocol_mutations(tmp_path: Path) -> None:
    config = runner._load_config(CONFIG)
    assert config["mode"] == "research_only_no_orders"
    assert config["safety"]["operational_action"] == "NO_TRADE"

    mutations: tuple[tuple[str, Any], ...] = (
        ("purge", 60),
        ("tolerance", 4.0),
        ("threshold", 0.49),
        ("symbol", "LTCUSDT"),
    )
    for name, value in mutations:
        changed = deepcopy(config)
        if name == "purge":
            changed["splits"]["purge_minutes"] = value
        elif name == "tolerance":
            changed["execution"]["acceptable_exit_tolerance_bps"] = value
        elif name == "threshold":
            changed["search"]["inner_sell_probability_threshold"] = value
        else:
            changed["data"]["symbols"][0] = value
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(changed), encoding="utf-8")
        with pytest.raises(ValueError):
            runner._load_config(path)


def test_performance_handles_timezone_partial_day_and_all_wins() -> None:
    metrics = runner._performance(
        _trades(),
        cost_bps=21.0,
        starting_cash=100.0,
        start_time=pd.Timestamp("2026-01-01T06:00:00Z"),
        end_time=pd.Timestamp("2026-01-02T12:00:00Z"),
    )

    assert metrics["profit_factor"] is None
    assert len(cast(dict[str, float], metrics["daily_log_returns"])) == 2
    assert float(metrics["maximum_symbol_trade_share"]) == pytest.approx(0.9)
    assert float(metrics["maximum_symbol_exposure_share"]) == pytest.approx(60 / 69)
    json.dumps(metrics, allow_nan=False)


def test_conservative_drawdown_catches_recovered_intratrade_loss() -> None:
    highs = np.full((80, 10), 100.0, dtype=np.float64)
    lows = np.full((80, 10), 100.0, dtype=np.float64)
    lows[1:61, 0] = 50.0
    data = SimpleNamespace(high_prices=highs, low_prices=lows)
    drawdown = runner._conservative_intratrade_drawdown_bps(
        cast(runner.CampaignData, data),
        _trades().iloc[:1],
        21.0,
    )

    assert drawdown < -5_000.0


def test_selection_seal_detects_manifest_field_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = (
        runner.ENTRY_CHECKPOINT_NAME,
        runner.EXIT_CHECKPOINT_NAME,
        runner.TRIALS_NAME,
        runner.CALIBRATION_NAME,
    )
    for name in artifacts:
        (tmp_path / name).write_bytes(name.encode())
    selection: dict[str, object] = {
        "campaign_id": "campaign",
        "status": "SELECTION_FROZEN_LOCKED_SCORE_UNOPENED",
        "smoke": False,
        "source_sha256": {"source": "hash"},
        "data_sha256": {"data": "hash"},
        "archive_sha256": {"archive": "hash"},
        "entry_checkpoint_sha256": runner._sha256_file(
            tmp_path / runner.ENTRY_CHECKPOINT_NAME
        ),
        "exit_checkpoint_sha256": runner._sha256_file(
            tmp_path / runner.EXIT_CHECKPOINT_NAME
        ),
        "trials_sha256": runner._sha256_file(tmp_path / runner.TRIALS_NAME),
        "calibration_sha256": runner._sha256_file(
            tmp_path / runner.CALIBRATION_NAME
        ),
        "selected_sell_probability_threshold": 0.5,
    }
    runner._write_json(tmp_path / runner.SELECTION_NAME, selection)
    runner._write_json(
        tmp_path / runner.SELECTION_SEAL_NAME,
        {
            "campaign_id": "campaign",
            "selection_manifest_sha256": runner._sha256_file(
                tmp_path / runner.SELECTION_NAME
            ),
        },
    )
    monkeypatch.setattr(
        runner,
        "_source_and_data_hashes",
        lambda _config, _data: (
            {"source": "hash"},
            {"data": "hash"},
            {"archive": "hash"},
        ),
    )
    runner._verify_selection_integrity(
        tmp_path,
        CONFIG,
        selection,
        cast(runner.CampaignData, object()),
    )

    selection["selected_sell_probability_threshold"] = 0.65
    runner._write_json(tmp_path / runner.SELECTION_NAME, selection)
    with pytest.raises(ValueError, match="frozen seal"):
        runner._verify_selection_integrity(
            tmp_path,
            CONFIG,
            selection,
            cast(runner.CampaignData, object()),
        )


def test_score_open_marker_is_exclusive(tmp_path: Path) -> None:
    path = tmp_path / runner.LOCKED_SCORE_OPENED_NAME
    runner._write_json_exclusive(path, {"opened": True})

    with pytest.raises(FileExistsError):
        runner._write_json_exclusive(path, {"opened": True})

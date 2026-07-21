from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from quantbot.ml.overwiner_buy_refiner import (
    BUY_REFINER_INPUT_COUNT,
    BuyRefinerDataset,
    PrecisionFrontierRow,
)
from scripts import refine_overwiner_forced_buys as runner
from scripts import train_overwiner_forced_entry_exit as base_runner

CONFIG = Path("config/overwiner-buy-refiner.research.yaml")


def _bundle() -> runner.LedgerBundle:
    trades = pd.DataFrame(
        {
            "trade_id": pd.Series([101, 102, 103], dtype="int64"),
            "symbol": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
            "pair_id": pd.Series([0, 1, 2], dtype="int64"),
            "entry_open_index": pd.Series([1, 21, 41], dtype="int64"),
            "exit_open_index": pd.Series([11, 31, 51], dtype="int64"),
            "entry_price": [100.125, 200.25, 50.0625],
            "gross_bps": [52.5, -17.25, 75.125],
            "holding_minutes": pd.Series([10, 10, 10], dtype="int64"),
            "timeout_minutes": pd.Series([60, 60, 60], dtype="int64"),
            "exit_reason": ["sell_probability", "remaining_zero", "timeout"],
            "entry_time": pd.to_datetime(
                [
                    "2026-01-01T00:01:00Z",
                    "2026-01-01T00:21:00Z",
                    "2026-01-01T00:41:00Z",
                ],
                utc=True,
            ),
            "exit_time": pd.to_datetime(
                [
                    "2026-01-01T00:11:00Z",
                    "2026-01-01T00:31:00Z",
                    "2026-01-01T00:51:00Z",
                ],
                utc=True,
            ),
            "robust_net_31bps": [21.5, -48.25, 44.125],
            "robust_profitable": [True, False, True],
        }
    )
    dataset = BuyRefinerDataset(
        features=np.zeros((3, BUY_REFINER_INPUT_COUNT), dtype=np.float32),
        profitable=np.asarray([True, False, True], dtype=bool),
        net_bps=np.asarray([21.5, -48.25, 44.125], dtype=np.float32),
        entry_time_ns=trades["entry_time"].astype("int64").to_numpy(),
    )
    dataset.validate()
    return runner.LedgerBundle(dataset=dataset, trades=trades)


def _set_nested(config: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    current: dict[str, Any] = config
    for key in path[:-1]:
        current = cast(dict[str, Any], current[key])
    current[path[-1]] = value


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("mode",), "paper"),
        (("safety", "research_only"), False),
        (("safety", "post_hoc_consumed_evidence"), False),
        (("safety", "refiner_may_abstain"), False),
        (("safety", "operational_action"), "BUY"),
        (("safety", "trade_authorized"), True),
        (("safety", "deployment_ready"), True),
        (("safety", "no_mainnet_order_path"), False),
        (("safety", "score_may_not_repair_model_or_policy"), False),
        (("base_model", "epochs"), 3),
        (("base_model", "robust_label_cost_bps"), 21.0),
        (("splits", "purge_minutes"), 60),
        (("splits", "oof_folds"), []),
        (("splits", "final_base_train_end_exclusive"), "2026-01-01T00:00:00Z"),
        (("splits", "threshold_calibration_start"), "2025-11-01T00:00:00Z"),
        (("splits", "consumed_score_start"), "2026-01-01T00:00:00Z"),
        (("splits", "consumed_score_terminal_open"), "2026-07-01T00:00:00Z"),
        (("sampling", "oof_entry_rows"), 1),
        (("sampling", "deterministic_seed"), 1),
        (("refiner", "maximum_rounds"), 6),
        (("data", "interval"), "5m"),
    ),
)
def test_frozen_config_loads_and_rejects_protocol_or_safety_mutations(
    tmp_path: Path,
    path: tuple[str, ...],
    value: object,
) -> None:
    config = runner._load_config(CONFIG)
    assert config["mode"] == "research_only_no_orders"
    assert config["safety"]["operational_action"] == "NO_TRADE"
    assert config["safety"]["trade_authorized"] is False

    changed = deepcopy(config)
    _set_nested(changed, path, value)
    mutated = tmp_path / ("-".join(path) + ".yaml")
    mutated.write_text(yaml.safe_dump(changed), encoding="utf-8")

    with pytest.raises(ValueError):
        runner._load_config(mutated)


@pytest.mark.parametrize(
    ("probabilities", "threshold", "expected"),
    (
        ([0.50, 0.75, 1.00], 0.50, [True, True, True]),
        ([0.00, 0.25, 0.49], 0.50, [False, False, False]),
        ([0.10, 0.50, 0.90], 0.50, [False, True, True]),
    ),
)
def test_candidate_frame_filters_without_mutating_or_recomputing_the_ledger(
    probabilities: list[float],
    threshold: float,
    expected: list[bool],
) -> None:
    bundle = _bundle()
    original = bundle.trades.copy(deep=True)

    result = runner._candidate_frame(
        bundle,
        np.asarray(probabilities, dtype=np.float32),
        threshold,
    )

    pd.testing.assert_frame_equal(
        result.loc[:, original.columns],
        original,
        check_exact=True,
    )
    pd.testing.assert_frame_equal(bundle.trades, original, check_exact=True)
    assert result["accepted"].tolist() == expected
    np.testing.assert_array_equal(
        result["refiner_probability"].to_numpy(dtype=np.float32),
        np.asarray(probabilities, dtype=np.float32),
    )


def test_candidate_frame_rejects_probability_ledger_length_mismatch() -> None:
    with pytest.raises(ValueError, match="do not align"):
        runner._candidate_frame(
            _bundle(),
            np.asarray([0.5, 0.6], dtype=np.float32),
            0.5,
        )


def test_round_search_skips_an_unsupported_round_and_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = runner._load_config(CONFIG)
    dataset = _bundle().dataset
    invalid = PrecisionFrontierRow(
        threshold=0.50,
        trades=0,
        active_days=0,
        wins=0,
        precision=0.0,
        recall=0.0,
        precision_wilson_lower_95=0.0,
        mean_net_bps=0.0,
        median_net_bps=0.0,
        total_log_return=0.0,
        eligible_count_days=False,
        profitable=False,
    )
    valid = PrecisionFrontierRow(
        threshold=0.50,
        trades=30,
        active_days=15,
        wins=1,
        precision=1.0 / 30.0,
        recall=0.5,
        precision_wilson_lower_95=0.0059,
        mean_net_bps=-10.0,
        median_net_bps=-10.0,
        total_log_return=-0.03,
        eligible_count_days=True,
        profitable=False,
    )
    frontiers = iter([(invalid,), (valid,), (valid,), (valid,), (valid,)])
    fit = cast(
        runner.RefinerFit,
        SimpleNamespace(
            model=object(),
            epoch_metrics=({"weighted_bce": 1.0},),
            probabilities=np.asarray([0.1, 0.1, 0.1], dtype=np.float32),
        ),
    )
    monkeypatch.setattr(runner, "_train_refiner_round", lambda *_args: fit)
    monkeypatch.setattr(
        runner,
        "_predict_refiner",
        lambda *_args: np.asarray([0.1, 0.1, 0.1], dtype=np.float32),
    )
    monkeypatch.setattr(runner, "_frontier", lambda *_args: next(frontiers))

    selected_round, ledger, supported = runner._run_round_search(
        config,
        dataset,
        dataset,
        torch.device("cpu"),
    )

    assert selected_round == 2
    assert not supported
    assert ledger.loc[ledger["round"] == 1, "round_has_supported_threshold"].eq(False).all()
    assert ledger.loc[ledger["round"] == 2, "round_has_supported_threshold"].eq(True).all()


def _campaign_data(rows: int = 121) -> object:
    minute_ns = 60_000_000_000
    timestamps = np.arange(rows, dtype=np.int64) * minute_ns
    prices = np.full((rows, 10), 100.0, dtype=np.float64)
    return SimpleNamespace(
        store=SimpleNamespace(timestamps=timestamps),
        high_prices=prices.copy(),
        low_prices=prices.copy(),
    )


def test_filtered_performance_empty_result_stays_cash_and_is_json_safe() -> None:
    metrics = runner._filtered_performance(
        cast(base_runner.CampaignData, _campaign_data()),
        pd.DataFrame(),
        cost_bps=31.0,
        starting_cash=123.45,
        start_open=0,
        terminal_open=120,
    )

    assert metrics["trades"] == 0
    assert metrics["final_equity"] == pytest.approx(123.45)
    assert metrics["total_log_return"] == 0.0
    assert metrics["exposure_fraction"] == 0.0
    assert metrics["valid_idle_minutes"] == 120
    assert metrics["active_days"] == 0
    assert metrics["profit_factor"] is None
    json.dumps(metrics, allow_nan=False)


def test_filtered_performance_uses_only_accepted_ledger_rows() -> None:
    bundle = _bundle()
    original = bundle.trades.copy(deep=True)
    accepted = runner._candidate_frame(
        bundle,
        np.asarray([0.9, 0.1, 0.2], dtype=np.float32),
        0.5,
    ).loc[lambda frame: frame["accepted"]]

    metrics = runner._filtered_performance(
        cast(base_runner.CampaignData, _campaign_data()),
        accepted,
        cost_bps=21.0,
        starting_cash=100.0,
        start_open=0,
        terminal_open=120,
    )

    assert metrics["trades"] == 1
    assert metrics["gross_mean_bps"] == pytest.approx(52.5)
    assert metrics["net_mean_bps"] == pytest.approx(31.5)
    assert metrics["exposure_fraction"] == pytest.approx(10 / 120)
    assert metrics["valid_idle_minutes"] == 110
    assert metrics["active_days"] == 1
    pd.testing.assert_frame_equal(bundle.trades, original, check_exact=True)


def _sealed_selection(tmp_path: Path) -> dict[str, object]:
    artifacts = (
        runner.BASE_ENTRY_NAME,
        runner.BASE_EXIT_NAME,
        runner.REFINER_NAME,
        runner.ROUND_FRONTIER_NAME,
        runner.CALIBRATION_NAME,
        runner.OOF_CANDIDATES_NAME,
    )
    for name in artifacts:
        (tmp_path / name).write_bytes(name.encode("utf-8"))
    selection: dict[str, object] = {
        "schema_version": "overwiner-buy-refiner-selection.v1",
        "campaign_id": "overwiner_buy_refiner_posthoc_20260705_v1",
        "status": "REFINER_SELECTION_FROZEN_CONSUMED_SCORE_UNOPENED",
        "smoke": False,
        "source_sha256": {"source": "hash"},
        "data_sha256": {"data": "hash"},
        "archive_sha256": {"archive": "hash"},
        "inherited_selection_sha256": "inherited-hash",
        "base_entry_checkpoint_sha256": base_runner._sha256_file(
            tmp_path / runner.BASE_ENTRY_NAME
        ),
        "base_exit_checkpoint_sha256": base_runner._sha256_file(
            tmp_path / runner.BASE_EXIT_NAME
        ),
        "refiner_checkpoint_sha256": base_runner._sha256_file(
            tmp_path / runner.REFINER_NAME
        ),
        "round_frontier_sha256": base_runner._sha256_file(
            tmp_path / runner.ROUND_FRONTIER_NAME
        ),
        "calibration_sha256": base_runner._sha256_file(
            tmp_path / runner.CALIBRATION_NAME
        ),
        "oof_candidates_sha256": base_runner._sha256_file(
            tmp_path / runner.OOF_CANDIDATES_NAME
        ),
    }
    base_runner._write_json(tmp_path / runner.SELECTION_NAME, selection)
    base_runner._write_json(
        tmp_path / runner.SELECTION_SEAL_NAME,
        {
            "schema_version": "overwiner-buy-refiner-selection-seal.v1",
            "campaign_id": "overwiner_buy_refiner_posthoc_20260705_v1",
            "selection_manifest_sha256": base_runner._sha256_file(
                tmp_path / runner.SELECTION_NAME
            )
        },
    )
    return selection


def test_selection_verifier_detects_seal_and_artifact_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = runner._load_config(CONFIG)
    inherited_path = Path(str(config["data"]["inherited_config"]))
    selection = _sealed_selection(tmp_path)
    data = cast(base_runner.CampaignData, object())
    monkeypatch.setattr(
        runner,
        "_source_and_data_hashes",
        lambda _config, _inherited, _data: (
            {"source": "hash"},
            {"data": "hash"},
            {"archive": "hash"},
        ),
    )
    monkeypatch.setattr(
        runner,
        "_verify_inherited_selection",
        lambda _config, _inherited, _data: "inherited-hash",
    )

    runner._verify_selection(
        tmp_path,
        CONFIG,
        config,
        inherited_path,
        data,
        selection,
    )

    (tmp_path / runner.REFINER_NAME).write_bytes(b"tampered checkpoint")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        runner._verify_selection(
            tmp_path,
            CONFIG,
            config,
            inherited_path,
            data,
            selection,
        )

    (tmp_path / runner.REFINER_NAME).write_bytes(
        runner.REFINER_NAME.encode("utf-8")
    )
    selection["selected_threshold"] = 0.99
    base_runner._write_json(tmp_path / runner.SELECTION_NAME, selection)
    with pytest.raises(ValueError, match="differs from its seal"):
        runner._verify_selection(
            tmp_path,
            CONFIG,
            config,
            inherited_path,
            data,
            selection,
        )

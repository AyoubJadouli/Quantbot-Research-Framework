from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import yaml

from quantbot.ml.overwiner import ONE_MINUTE_NS
from quantbot.ml.overwiner_architecture_screen import CANONICAL_ACTION_COORDINATES
from quantbot.ml.overwiner_cadence30 import (
    POLICY_NAMES,
    Cadence30ActionSpace,
    Cadence30FoldArrays,
    evaluate_all_policies,
)
from scripts import evaluate_overwiner_cadence30 as runner
from scripts.screen_overwiner_architectures import ScreenData

CONFIG_PATH = Path("config/overwiner-cadence30.research.yaml")


def _data(rows: int = 256) -> ScreenData:
    return ScreenData(
        features=np.zeros((rows, 10, 44), dtype=np.float32),
        timestamps=np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS,
        availability=np.ones((rows, 10), dtype=bool),
        open_prices=np.full((rows, 10), 100.0, dtype=np.float32),
        close_prices=np.full((rows, 10), 101.0, dtype=np.float32),
        target_valid=np.zeros((rows, 10), dtype=bool),
        symbols=tuple(f"PAIR{pair}" for pair in range(10)),
        feature_names=tuple(
            "return_15_bps"
            if index == 2
            else "return_60_bps"
            if index == 4
            else f"feature_{index}"
            for index in range(44)
        ),
        coordinates=CANONICAL_ACTION_COORDINATES,
    )


def _action_space() -> Cadence30ActionSpace:
    return Cadence30ActionSpace.from_exit_offsets(
        CANONICAL_ACTION_COORDINATES.exit_offset_minutes
    )


def test_config_freezes_posthoc_safety_policies_fees_and_gate() -> None:
    config = runner._load_config(CONFIG_PATH)

    assert config["mode"] == "research_only_no_orders"
    assert config["safety"]["default_action"] == "NO_TRADE"
    assert config["safety"]["trade_authorized"] is False
    assert config["post_hoc"]["exploratory_only"] is True
    assert tuple(config["policy"]["names"]) == POLICY_NAMES
    assert config["data"]["base_round_trip_cost_bps"] == 21.0
    assert config["data"]["additional_stress_bps"] == 10.0
    assert config["gate"]["minimum_fold_stressed_mean_net_bps"] == 0.0
    assert config["gate"]["bootstrap_resamples"] == 10_000
    assert config["prefix"]["row_ceiling_exclusive"] == 351_360


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    (
        ("safety", "default_action", "TRADE", "safety contract"),
        ("data", "base_round_trip_cost_bps", 20.0, "data contract"),
        ("gate", "bootstrap_resamples", 9999, "gate contract"),
        ("policy", "maximum_exit_offset_minutes", 30, "policy contract"),
    ),
)
def test_config_fails_closed_on_contract_change(
    tmp_path: Path,
    section: str,
    key: str,
    value: object,
    match: str,
) -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw[section][key] = value
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        runner._load_config(changed)


def test_full_month_grids_are_exact_and_end_before_eligible_targets() -> None:
    expected = {
        "july": (1_488, 131_040, 175_650, 175_679),
        "september": (1_440, 220_320, 263_490, 263_519),
        "november": (1_440, 308_160, 351_330, 351_359),
    }

    for fold in runner.FROZEN_FOLDS:
        positions = runner._validation_positions(fold)
        count, first, last, last_target = expected[fold.fold_id]
        assert len(positions) == count
        assert int(positions[0]) == first
        assert int(positions[-1]) == last
        assert int(positions[-1]) + 29 == last_target
        assert np.all(np.diff(positions) == 30)


def test_eligible_targets_ignore_full_surface_validity_and_never_read_beyond_29() -> None:
    data = _data(rows=200)
    data.open_prices[130:] = np.nan
    data.close_prices[130:] = np.nan
    actions = _action_space()

    targets = runner._eligible_target_surfaces(
        data,
        np.asarray([100], dtype=np.int64),
        actions,
    )

    assert targets.shape == (1, 10, 76)
    assert np.isfinite(targets).all()
    assert np.allclose(targets, 79.0)
    assert not data.target_valid[100].any()
    assert int(actions.eligible_exit_offset_minutes.max()) == 29


def test_eligible_target_helper_rejects_crossing_the_hard_ceiling() -> None:
    data = _data(rows=256)
    with pytest.raises(IndexError, match="pre-December ceiling"):
        runner._eligible_target_surfaces(
            data,
            np.asarray([351_331], dtype=np.int64),
            _action_space(),
        )


def test_smoke_requires_complete_utc_days_and_never_becomes_evidence() -> None:
    runner._validate_smoke_slots(runner.FROZEN_FOLDS[:1], 48)
    runner._validate_smoke_slots(runner.FROZEN_FOLDS[:1], 96)
    with pytest.raises(ValueError, match="multiple of 48"):
        runner._validate_smoke_slots(runner.FROZEN_FOLDS[:1], 47)
    with pytest.raises(ValueError, match="multiple of 48"):
        runner._validate_smoke_slots(runner.FROZEN_FOLDS[:1], 49)
    assert (
        runner._terminal_status(smoke=True, results=())
        == "SMOKE_COMPLETED_NO_INTERPRETATION"
    )


def test_trade_csv_rows_expose_delayed_entry_and_nonoverlapping_exit() -> None:
    actions = _action_space()
    slots = 48
    eligible = actions.eligible_count
    timestamps = (
        np.datetime64("2025-07-01T00:00:00", "ns").astype(np.int64)
        + np.arange(slots, dtype=np.int64) * 30 * ONE_MINUTE_NS
    )
    fold = Cadence30FoldArrays(
        fold_id="july",
        timestamps_ns=timestamps,
        small_gru_expected_net_bps=np.zeros((slots, 10, eligible), dtype=np.float32),
        fit_constant_net_bps=np.zeros((10, eligible), dtype=np.float32),
        return15=np.zeros((slots, 10), dtype=np.float32),
        return60=np.zeros((slots, 10), dtype=np.float32),
        realized_net_bps=np.full((slots, 10, eligible), 40.0, dtype=np.float32),
    )
    results = evaluate_all_policies((fold,), actions)

    rows = runner._trade_rows(results, _data())

    assert len(rows) == slots * len(POLICY_NAMES)
    first = rows[0]
    assert first["symbol"] == "PAIR0"
    decision_timestamp = cast(int, first["decision_timestamp_ns"])
    entry_delay = cast(int, first["entry_delay_minutes"])
    exit_timestamp = cast(int, first["exit_timestamp_ns"])
    assert first["entry_timestamp_ns"] == (
        decision_timestamp + (entry_delay + 1) * ONE_MINUTE_NS
    )
    assert exit_timestamp < decision_timestamp + 30 * ONE_MINUTE_NS
    assert first["stressed_net_bps_after_21plus10bps"] == 30.0
    compact = runner._compact_policy_result(results[0])
    assert "trades" not in compact
    compact_folds = cast(Sequence[Mapping[str, object]], compact["folds"])
    assert compact_folds[0]["trades"] == 48


def test_reference_hash_and_frozen_checkpoint_list_are_present() -> None:
    config = runner._load_config(CONFIG_PATH)
    summary = runner._reference_summary(config)

    assert summary["status"] == "EXPLORATORY_SMALL_GRU_REJECTED"
    assert summary["smoke"] is False
    assert summary["december_opened"] is False
    assert summary["january_opened"] is False
    assert set(runner.EXPECTED_CHECKPOINT_HASHES) == {
        "july",
        "september",
        "november",
    }

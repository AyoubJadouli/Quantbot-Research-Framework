from __future__ import annotations

import inspect
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import train_overwiner_after_min_policy as runner
from scripts import train_overwiner_forced_entry_exit as base_runner

CONFIG = Path("config/overwiner-after-min-buy-sell.research.yaml")


def _set_nested(config: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    current = config
    for key in path[:-1]:
        current = cast(dict[str, Any], current[key])
    current[path[-1]] = value


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("mode",), "paper"),
        (("target", "centered_low_radius_minutes"), 59),
        (("target", "minimum_gross_gain_bps"), 39.0),
        (("target", "centered_low_tie_rule"), "latest"),
        (("target", "after_min_offsets_inclusive"), [-59, 0]),
        (("target", "purge_decisions"), 60),
        (("buy_model", "epochs_per_round"), 3),
        (("buy_model", "maximum_rounds"), 6),
        (("sell_policy", "hold_minutes"), [5, 15, 30, 60]),
        (("sell_policy", "stop_bps"), [None, 30.0, 60.0]),
        (("sell_policy", "round_trip_cost_bps"), 20.0),
        (("splits", "final_calibration_platt_days"), [1, 8]),
        (("splits", "final_calibration_internal_embargo_day"), 7),
        (("splits", "final_calibration_threshold_days"), [8, 14]),
        (("splits", "final_joint_terminal_decision"), "2025-12-31T22:59:00Z"),
        (("safety", "centered_future_values_are_targets_only"), False),
        (("safety", "operational_action"), "BUY"),
        (("safety", "trade_authorized"), True),
        (("safety", "deployment_ready"), True),
        (("safety", "no_mainnet_order_path"), False),
        (("safety", "consumed_score_may_not_tune"), False),
    ),
)
def test_config_is_exact_and_rejects_protocol_or_safety_mutations(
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


def test_decision_range_discards_the_last_61_decisions_at_a_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = cast(
        base_runner.CampaignData,
        SimpleNamespace(store=SimpleNamespace(timestamps=np.arange(200))),
    )
    lookup = {"start": 60, "boundary": 130}
    monkeypatch.setattr(
        runner,
        "_timestamp_index",
        lambda _timestamps, value: lookup[value],
    )

    decisions = runner._decision_range(data, "start", "boundary")

    assert decisions[0] == 60
    assert decisions[-1] == 68
    assert 69 not in decisions
    assert 68 + 61 == 129


def test_decision_through_includes_terminal_only_with_a_complete_future_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = cast(
        base_runner.CampaignData,
        SimpleNamespace(
            store=SimpleNamespace(timestamps=np.arange(200), time_rows=200)
        ),
    )
    lookup = {"start": 60, "terminal": 138, "too_late": 139}
    monkeypatch.setattr(
        runner,
        "_timestamp_index",
        lambda _timestamps, value: lookup[value],
    )

    decisions = runner._decision_through(data, "start", "terminal")
    assert decisions[0] == 60
    assert decisions[-1] == 138
    with pytest.raises(ValueError, match="complete 60-minute path"):
        runner._decision_through(data, "start", "too_late")


def test_partial_oof_mining_partition_has_exact_61_row_target_purge() -> None:
    decisions = np.arange(1_000, 2_000, dtype=np.int64)

    provisional, gap, mining = runner._purged_partial_oof_partition(decisions)

    boundary = int(mining[0])
    assert provisional[-1] == boundary - 62
    assert gap[0] == boundary - 61
    assert gap[-1] == boundary - 1
    assert int(provisional[-1]) + 61 < boundary
    np.testing.assert_array_equal(
        np.concatenate((provisional, gap, mining)),
        decisions,
    )


def test_partial_oof_mining_purge_survives_bounded_sampling_gaps() -> None:
    decisions = runner._bounded_indices(
        np.arange(10_000, 100_000, dtype=np.int64),
        2_048,
    )

    provisional, gap, mining = runner._purged_partial_oof_partition(decisions)

    assert len(gap) >= 1
    assert int(provisional[-1]) + 61 < int(mining[0])
    np.testing.assert_array_equal(
        np.concatenate((provisional, gap, mining)),
        decisions,
    )


def test_final_calibration_has_fresh_platt_embargo_and_threshold_partitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timestamps = (
        pd.date_range(
            "2025-12-01T00:00:00Z",
            "2025-12-15T00:00:00Z",
            freq="1min",
            inclusive="left",
        )
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )
    data = cast(
        base_runner.CampaignData,
        SimpleNamespace(store=SimpleNamespace(timestamps=timestamps)),
    )
    monkeypatch.setattr(
        runner,
        "_decision_range",
        lambda _data, _start, _end: np.arange(len(timestamps), dtype=np.int64),
    )

    fit, threshold = runner._final_calibration_parts(
        data,
        runner._load_config(CONFIG),
        smoke=False,
    )

    fit_days = pd.to_datetime(timestamps[fit], unit="ns", utc=True).day
    threshold_days = pd.to_datetime(timestamps[threshold], unit="ns", utc=True).day
    assert set(fit_days) == set(range(1, 8))
    assert set(threshold_days) == set(range(9, 15))
    assert 8 not in fit_days
    assert 8 not in threshold_days


def test_exact_frontier_tie_keeps_audit_and_final_policy_threshold_consistent() -> None:
    frontier = pd.DataFrame(
        {
            "round": [1, 1, 2, 2],
            "threshold": [0.50, 0.90, 0.50, 0.90],
            "accepted": [40] * 4,
            "wins": [32] * 4,
            "precision": [0.80] * 4,
            "precision_wilson_lower_95": [0.65] * 4,
            "active_days": [20] * 4,
            "symbols": [4] * 4,
            "supported": [True] * 4,
        }
    )

    audit_selection = runner._select_threshold(frontier.loc[frontier["round"] == 1])
    selected_round, policy_threshold = runner._select_round_and_threshold(frontier)

    assert selected_round == 1
    assert float(audit_selection["threshold"]) == 0.90
    assert policy_threshold == float(audit_selection["threshold"])


def test_hash_and_exclusive_marker_helpers_are_deterministic(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("after-min\n", encoding="utf-8")
    first = runner._sha256_file(artifact)
    second = runner._sha256_file(artifact)
    assert first == second
    assert len(first) == 64

    marker = tmp_path / "opened.json"
    runner._write_json_exclusive(
        marker,
        {"operational_action": "NO_TRADE", "trade_authorized": False},
    )
    assert json.loads(marker.read_text(encoding="utf-8"))["operational_action"] == "NO_TRADE"
    with pytest.raises(FileExistsError):
        runner._write_json_exclusive(marker, {"operational_action": "NO_TRADE"})


def test_episode_set_rejects_overlapping_maximum_horizons() -> None:
    episodes = runner.EpisodeSet(
        frame=pd.DataFrame({"decision_index": [70, 130]}),
        contexts=np.zeros((2, 1), dtype=np.float32),
        surfaces=np.zeros((2, 30), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="overlap|reservation"):
        episodes.validate(input_size=1, actions=30)

    nonoverlapping = runner.EpisodeSet(
        frame=pd.DataFrame({"decision_index": [70, 131]}),
        contexts=episodes.contexts,
        surfaces=episodes.surfaces,
    )
    nonoverlapping.validate(input_size=1, actions=30)


def test_sequential_replay_skips_overlap_and_allows_decision_at_exit_open() -> None:
    rows = 180
    opens = np.full((rows, 10), 100.0, dtype=np.float64)
    lows = np.full_like(opens, 99.9)
    timestamps = (
        pd.date_range("2025-11-01T00:00:00Z", periods=rows, freq="1min")
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )
    data = cast(
        base_runner.CampaignData,
        SimpleNamespace(
            store=SimpleNamespace(timestamps=timestamps),
            prices=SimpleNamespace(open_prices=opens),
            low_prices=lows,
        ),
    )
    episodes = runner.EpisodeSet(
        frame=pd.DataFrame(
            {
                "fold": ["nov_2025"] * 3,
                "decision_index": [70, 72, 76],
                "pair_id": [0, 1, 2],
                "symbol": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
                "buy_probability": [0.9, 0.8, 0.7],
            }
        ),
        contexts=np.zeros((3, 167), dtype=np.float32),
        surfaces=np.zeros((3, 30), dtype=np.float32),
        reservation_minutes=0,
    )

    trades = runner._trade_frame_from_actions(
        data,
        episodes,
        np.zeros(3, dtype=np.int64),  # action 0 is hold-five with no stop
        model_name="test",
    )

    assert trades["candidate_episode_position"].tolist() == [0, 2]
    assert trades["decision_index"].tolist() == [70, 76]
    assert trades["entry_open_index"].tolist() == [71, 77]
    assert trades["exit_open_index"].tolist() == [76, 82]
    assert trades["trade_id"].tolist() == [0, 1]


def test_artifact_manifest_hashes_material_outputs_and_keeps_no_trade(
    tmp_path: Path,
) -> None:
    (tmp_path / "summary.json").write_text(
        json.dumps({"operational_action": "NO_TRADE", "trade_authorized": False}),
        encoding="utf-8",
    )
    (tmp_path / "rounds.csv").write_text("round,precision\n1,0.8\n", encoding="utf-8")

    runner._write_artifact_manifest(tmp_path)

    manifest = json.loads(
        (tmp_path / runner.ARTIFACT_MANIFEST_NAME).read_text(encoding="utf-8")
    )
    assert manifest == {
        "rounds.csv": runner._sha256_file(tmp_path / "rounds.csv"),
        "summary.json": runner._sha256_file(tmp_path / "summary.json"),
    }
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary == {"operational_action": "NO_TRADE", "trade_authorized": False}


def test_selection_seal_binds_november_evidence_before_final_windows() -> None:
    source = inspect.getsource(runner._run_campaign)
    learned_write = source.index("november_learned.to_csv")
    constant_write = source.index("november_constant.to_csv")
    metrics_write = source.index("out / NOVEMBER_METRICS_NAME")
    selection_start = source.index("selection: dict[str, object]")
    seal_start = source.index("out / SELECTION_SEAL_NAME", selection_start)
    december_start = source.index("december_indices =", seal_start)

    assert max(learned_write, constant_write, metrics_write) < selection_start
    assert selection_start < seal_start < december_start
    selection_source = source[selection_start:seal_start]
    assert "november_learned_trades_sha256" in selection_source
    assert "november_constant_trades_sha256" in selection_source
    assert "november_metrics_sha256" in selection_source
    seal_source = source[seal_start:december_start]
    assert "selection_manifest_sha256" in seal_source


def test_smoke_refuses_the_canonical_output_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = runner._load_config(CONFIG)
    canonical = str(config["reporting"]["output_dir"])
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_overwiner_after_min_policy", "--smoke", "--out", canonical],
    )

    with pytest.raises(SystemExit, match="explicit noncanonical"):
        runner.main()

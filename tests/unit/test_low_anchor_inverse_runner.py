from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quantbot.research.low_anchor_momentum import PROFILE_NAMES, ProfileResult
from scripts import backtest_low_anchor_inverse as runner
from scripts import backtest_low_anchor_momentum as base_runner

CONFIG_PATH = Path("config/low-anchor-inverse.research.yaml")


def test_config_freezes_spot_safe_inverse_and_plan0053_hashes() -> None:
    config = runner._load_config(CONFIG_PATH)

    assert config["mode"] == "research_only_no_orders"
    assert config["safety"]["long_only"] is True
    assert config["safety"]["fully_funded"] is True
    assert config["safety"]["no_short_selling"] is True
    assert config["safety"]["trade_authorized"] is False
    assert config["safety"]["operational_action"] == "NO_TRADE"
    assert config["inverse_signal"] == {
        "return_lookback_minutes": 120,
        "actual_return_threshold_bps": -50.0,
        "inverse_ranking_threshold_bps": 50.0,
        "eligibility_operator": "less_than",
        "selector": "minimum_actual_120m_return_lowest_pair_tie",
        "pair_tie_break": "lowest_pair_index",
        "persisted_attempt_return": "actual_negative_return",
        "ranking_transform": "negate_actual_120m_return",
        "only_controlled_change_from_plan0053": "cross_pair_selection_sign",
    }
    assert tuple(config["profiles"]) == PROFILE_NAMES
    assert config["controlled_base"] == runner.BASE_CONTRACT
    assert config["gate"]["bootstrap_confidence"] == 0.998


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    (
        ("safety", "long_only", False, "safety contract"),
        ("safety", "no_short_selling", False, "safety contract"),
        ("safety", "trade_authorized", True, "safety contract"),
        (
            "inverse_signal",
            "actual_return_threshold_bps",
            -49.0,
            "inverse signal contract",
        ),
        (
            "inverse_signal",
            "selector",
            "maximum_actual_return",
            "inverse signal contract",
        ),
        ("controlled_base", "core_sha256", "0" * 64, "Plan0053 base contract"),
        ("economics", "base_round_trip_cost_bps", 20.0, "economics contract"),
    ),
)
def test_config_rejects_unsafe_repair_or_base_drift(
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


def test_base_contract_and_full_local_archive_geometry_are_exact() -> None:
    config = runner._load_config(CONFIG_PATH)
    base_config, hashes = runner._verify_base_contract(config)
    base_archive = runner._mapping(base_config["archive"], "base archive")
    specs = base_runner._archive_specs(
        Path(str(base_archive["root"])),
        base_runner.SYMBOLS,
        load_stop_ns=base_runner.TRADE_STOP_NS,
    )

    assert hashes[str(Path(runner.BASE_CONTRACT["config_path"]).resolve())] == (
        runner.BASE_CONFIG_SHA256
    )
    assert hashes[str(Path(runner.BASE_CONTRACT["core_path"]).resolve())] == (
        runner.BASE_CORE_SHA256
    )
    assert hashes[str(Path(runner.BASE_CONTRACT["runner_path"]).resolve())] == (
        runner.BASE_RUNNER_SHA256
    )
    assert (
        hashes[str(Path(runner.BASE_CONTRACT["full_summary_path"]).resolve())]
        == runner.BASE_SUMMARY_SHA256
    )
    artifact_root = Path(runner.BASE_CONTRACT["full_summary_path"]).parent
    expected_artifacts = {
        "attempts.csv": "b48fa97802a7c96b98ed0c63e0adbb90bcae56472379eb3c9989330140eced01",
        "trades.csv": "8aef9a5e117d1e69a15b50f5bb6426e5d03130dd698bfc93dd9368178bc4432d",
        "daily.csv": "e911ad4f3c04b261cfae8f2ce3c1e6b69475f7a9c81b33de76db1429e0a3d9d9",
        "monthly.csv": "e1d697146b9cb5dbdef16d956cb7eea62d17e0a28cf2654dee8e23126f2144a5",
        "profiles.csv": "35ff31629fc8a8af42e8fc987a6afbbea5fa068fae557e9b3cc8cf2fe69d863e",
    }
    assert {
        name: hashes[str((artifact_root / name).resolve())] for name in expected_artifacts
    } == expected_artifacts
    assert len(hashes) == 4 + len(expected_artifacts)
    assert len(specs) == 450
    assert all(spec.path.is_file() for spec in specs)
    assert base_archive["root"] == "data/raw/overwiner-15m-1m"
    assert tuple(runner._sequence(base_config["symbols"], "symbols")) == (base_runner.SYMBOLS)


def test_validate_only_never_calls_inverse_profiles(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_market = SimpleNamespace(
        timestamps_ns=np.asarray([base_runner.HISTORY_START_NS], dtype=np.int64),
        symbols=base_runner.SYMBOLS,
        decision_start_ns=base_runner.TRADE_START_NS,
        decision_stop_ns=base_runner.TRADE_STOP_NS,
    )
    fake_provenance = tuple(object() for _ in range(450))
    monkeypatch.setattr(
        base_runner,
        "_load_market",
        lambda config, decision_stop_ns: (fake_market, fake_provenance),
    )
    monkeypatch.setattr(base_runner, "_provenance_hashes", lambda provenance: {})
    monkeypatch.setattr(base_runner, "_rehash_archives", lambda provenance: {})

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("validate-only must not run inverse profiles")

    monkeypatch.setattr(runner, "run_all_inverse_profiles", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backtest_low_anchor_inverse.py",
            "--config",
            str(CONFIG_PATH),
            "--validate-only",
        ],
    )

    assert runner.main() == 0
    output = capsys.readouterr().out
    assert "VALID_LOCAL_ARCHIVES_INVERSE_NO_BACKTEST" in output
    assert '"full_archive_contract": true' in output
    assert "NO_TRADE" in output


def test_smoke_status_is_non_evidentiary() -> None:
    assert runner._terminal_status((), smoke=True) == "SMOKE_COMPLETED_NO_INTERPRETATION"
    assert base_runner._smoke_stop(1) < base_runner.TRADE_STOP_NS
    with pytest.raises(ValueError, match="one and thirty"):
        base_runner._smoke_stop(31)


def test_persisted_attempt_validation_requires_actual_negative_return() -> None:
    valid = SimpleNamespace(attempts=(SimpleNamespace(trailing_2h_return_bps=-50.0001),))
    invalid = SimpleNamespace(attempts=(SimpleNamespace(trailing_2h_return_bps=-50.0),))

    runner._validate_inverse_attempts(cast(Sequence[ProfileResult], (valid,)))
    with pytest.raises(RuntimeError, match="actual return below -50"):
        runner._validate_inverse_attempts(cast(Sequence[ProfileResult], (invalid,)))


def test_source_hash_scope_includes_inverse_and_frozen_base() -> None:
    hashes = runner._source_hashes()

    expected_names = {
        "backtest_low_anchor_inverse.py",
        "low_anchor_inverse.py",
        "backtest_low_anchor_momentum.py",
        "low_anchor_momentum.py",
    }
    assert {Path(path).name for path in hashes} == expected_names
    assert all(len(value) == 64 for value in hashes.values())


def test_runner_has_no_broker_order_or_short_execution_dependency() -> None:
    source = Path("scripts/backtest_low_anchor_inverse.py").read_text(encoding="utf-8")

    assert "requests" not in source
    assert "BrokerPort" not in source
    assert "short_order" not in source
    assert "margin_order" not in source
    assert "create_order" not in source

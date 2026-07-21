from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

from scripts import train_overwiner_after_min_policy as v1
from scripts import train_overwiner_after_min_policy_v2 as v2
from scripts import train_overwiner_forced_entry_exit as loader

V2_CONFIG = Path("config/overwiner-after-min-buy-sell-v2.research.yaml")
V1_RESULT = Path("labs/results/overwiner-after-min-buy-sell/posthoc-20260705-v1")
V1_FROZEN_HASHES = {
    Path("config/overwiner-after-min-buy-sell.research.yaml"): (
        "9c12075baaeec4f4e3b7f9d96c300e6de55e65dff68c31e4d7e37459db0ecc52"
    ),
    Path("scripts/train_overwiner_after_min_policy.py"): (
        "b0c2f2177472daca9c32df50879f2349a8342109b5568e07f58b43b08d26a3d8"
    ),
    Path("src/quantbot/ml/overwiner_after_min_policy.py"): (
        "84448451dcc9135c603591ccd016973078b8c0c2f0370b4c254afce313b176d2"
    ),
    Path("docs/exec-plans/active/0060-overwiner-after-min-buy-sell-policy.md"): (
        "36cca85389aeec3f17e708ff4b82a61a5b6e1c365294d72ecda89e444737f074"
    ),
    V1_RESULT / "artifact-manifest.json": (
        "2d49cc69277c4c1a2ee1a06bc912e71603527f4da03eeea75ae812fcbea2ab0b"
    ),
    V1_RESULT / "summary.json": (
        "8934b9c14b7e59d227cc2f2f9104045173860e3f4a940b38cea9f1599b5588e4"
    ),
}
V1_ARTIFACT_MANIFEST_SHA256 = (
    "2d49cc69277c4c1a2ee1a06bc912e71603527f4da03eeea75ae812fcbea2ab0b"
)


def _set_nested(config: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    current = config
    for key in path[:-1]:
        current = cast(dict[str, Any], current[key])
    current[path[-1]] = value


def test_v2_has_exactly_four_adjustments_and_normalizes_to_v1() -> None:
    reference = v1._load_config(v2.V1_CONFIG)
    config = v2._load_config(V2_CONFIG)

    assert v2.ALLOWED_DIFFERENCES == (
        "campaign_id",
        "reporting.output_dir",
        "sell_policy.minimum_fit_episodes",
        "sell_policy.minimum_validation_episodes",
    )
    assert v2._difference_paths(reference, config) == v2.ALLOWED_DIFFERENCES
    assert v2._normalized_v1_equivalent(config) == reference
    assert config == v2._expected_v2_config()
    assert config["campaign_id"] == v2.V2_CAMPAIGN_ID
    assert config["reporting"]["output_dir"] == str(v2.V2_OUTPUT_DIR)
    assert config["sell_policy"]["minimum_fit_episodes"] == 200
    assert config["sell_policy"]["minimum_validation_episodes"] == 60


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("campaign_id",), "unexpected-v2"),
        (("reporting", "output_dir"), "labs/results/unsealed"),
        (("sell_policy", "minimum_fit_episodes"), 199),
        (("sell_policy", "minimum_validation_episodes"), 59),
        (("target", "minimum_gross_gain_bps"), 39.0),
        (("buy_model", "epochs_per_round"), 3),
        (("splits", "final_calibration_internal_embargo_day"), 7),
        (("safety", "operational_action"), "BUY"),
        (("unexpected_fifth_difference",), True),
    ),
)
def test_v2_rejects_wrong_adjustment_values_and_any_fifth_difference(
    tmp_path: Path,
    path: tuple[str, ...],
    value: object,
) -> None:
    changed = deepcopy(v2._load_config(V2_CONFIG))
    _set_nested(changed, path, value)
    candidate = tmp_path / "mutated-v2.yaml"
    candidate.write_text(yaml.safe_dump(changed), encoding="utf-8")

    with pytest.raises(ValueError, match="four frozen adjustments|canonical v1"):
        v2._load_config(candidate)


def test_v1_sources_and_canonical_result_artifacts_are_byte_immutable() -> None:
    expected_linkage = {
        str(path): expected for path, expected in V1_FROZEN_HASHES.items()
    }
    assert dict(v2.V1_IMMUTABLE_SHA256) == expected_linkage
    v2._verify_v1_immutable_linkage()
    for path, expected in V1_FROZEN_HASHES.items():
        assert v1._sha256_file(path) == expected

    manifest_path = V1_RESULT / v1.ARTIFACT_MANIFEST_NAME
    assert v1._sha256_file(manifest_path) == V1_ARTIFACT_MANIFEST_SHA256
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert isinstance(raw_manifest, dict)
    manifest = cast(dict[str, str], raw_manifest)
    assert manifest
    for name, expected in manifest.items():
        assert v1._sha256_file(V1_RESULT / name) == expected


def test_v2_fails_closed_if_any_v1_immutable_link_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_hash = v1._sha256_file

    def changed_hash(path: Path) -> str:
        if path == v2.V1_CONFIG:
            return "0" * 64
        return real_hash(path)

    monkeypatch.setattr(v1, "_sha256_file", changed_hash)

    with pytest.raises(ValueError, match="canonical v1 immutable linkage changed"):
        v2._verify_v1_immutable_linkage()


def test_v2_runtime_scope_hashes_v2_sources_and_restores_v1_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = cast(loader.CampaignData, SimpleNamespace())

    def inherited_source_hashes(
        config_path: Path,
        _inherited_path: Path,
        _data: loader.CampaignData,
    ) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
        return (
            {str(config_path): v1._sha256_file(config_path)},
            {"panel": "frozen"},
            {"archives": "frozen"},
        )

    original_write_json = v1._write_json
    monkeypatch.setattr(v1, "_source_and_data_hashes", inherited_source_hashes)

    with v2._v2_runtime_scope():
        sources, data_hashes, archives = v1._source_and_data_hashes(
            V2_CONFIG,
            Path("config/overwiner-forced-entry-exit.research.yaml"),
            data,
        )

    wrapper_path = Path(v2.__file__)
    assert sources[str(V2_CONFIG)] == v1._sha256_file(V2_CONFIG)
    assert sources[str(wrapper_path)] == v1._sha256_file(wrapper_path)
    assert sources[str(v2.V2_PLAN)] == v1._sha256_file(v2.V2_PLAN)
    assert data_hashes == {"panel": "frozen"}
    assert archives == {"archives": "frozen"}
    assert v1._source_and_data_hashes is inherited_source_hashes
    assert v1._write_json is original_write_json

    with pytest.raises(RuntimeError, match="scope failure"), v2._v2_runtime_scope():
        raise RuntimeError("scope failure")
    assert v1._source_and_data_hashes is inherited_source_hashes
    assert v1._write_json is original_write_json


def test_v2_decorates_results_as_underpowered_no_trade_never_promotable() -> None:
    summary = cast(
        dict[str, Any],
        v2._decorate_result_payload(
            Path(v1.SUMMARY_NAME),
            {
                "status": "HISTORICAL_CANDIDATE_NOT_DEPLOYABLE",
                "operational_action": "NO_TRADE",
            },
        ),
    )
    selection = cast(
        dict[str, Any],
        v2._decorate_result_payload(
            Path(v1.SELECTION_NAME),
            {"status": "SELECTION_FROZEN_BEFORE_FINAL_AND_CONSUMED_EVIDENCE"},
        ),
    )

    assert summary["status"] == v2.V2_STATUS
    assert summary["underlying_v1_runner_status"] == (
        "HISTORICAL_CANDIDATE_NOT_DEPLOYABLE"
    )
    assert selection["status"] == "SELECTION_FROZEN_BEFORE_FINAL_AND_CONSUMED_EVIDENCE"
    for payload in (summary, selection):
        assert payload["protocol_variant"] == "support_adjusted_underpowered_posthoc_v2"
        assert payload["underpowered"] is True
        assert payload["post_hoc"] is True
        assert payload["never_promotable"] is True
        assert payload["operational_action"] == "NO_TRADE"
        assert payload["trade_authorized"] is False
        assert payload["deployment_ready"] is False
        adjustment = cast(dict[str, Any], payload["support_adjustment"])
        assert adjustment["v2_minimum_fit_episodes"] == 200
        assert adjustment["v2_minimum_validation_episodes"] == 60
        assert adjustment["never_promotable"] is True
        assert adjustment["canonical_v1_sha256"] == v2.V1_IMMUTABLE_SHA256


def test_v2_smoke_refuses_its_canonical_output_before_loading_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_overwiner_after_min_policy_v2",
            "--smoke",
            "--out",
            str(v2.V2_OUTPUT_DIR),
        ],
    )

    with pytest.raises(SystemExit, match="explicit noncanonical"):
        v2.main()

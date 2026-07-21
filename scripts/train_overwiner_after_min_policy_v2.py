#!/usr/bin/env python3
"""Run the isolated support-adjusted v2 after-minimum diagnostic.

V2 delegates every target, model, and replay operation to the sealed v1 runner.  It accepts
exactly four configuration changes and can never produce a promotable result or an order path.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from scripts import train_overwiner_after_min_policy as v1
from scripts import train_overwiner_forced_entry_exit as loader

DEFAULT_CONFIG = Path("config/overwiner-after-min-buy-sell-v2.research.yaml")
V1_CONFIG = Path("config/overwiner-after-min-buy-sell.research.yaml")
V2_PLAN = Path(
    "docs/exec-plans/active/0061-overwiner-after-min-sell-underpowered-diagnostic.md"
)
V2_CAMPAIGN_ID = "overwiner_after_min_buy_sell_support_adjusted_posthoc_20260705_v2"
V2_OUTPUT_DIR = Path(
    "labs/results/overwiner-after-min-buy-sell/"
    "support-adjusted-posthoc-20260705-v2"
)
V2_STATUS = "SUPPORT_ADJUSTED_UNDERPOWERED_POSTHOC_NEVER_PROMOTABLE"

V1_IMMUTABLE_SHA256 = {
    "config/overwiner-after-min-buy-sell.research.yaml": (
        "9c12075baaeec4f4e3b7f9d96c300e6de55e65dff68c31e4d7e37459db0ecc52"
    ),
    "scripts/train_overwiner_after_min_policy.py": (
        "b0c2f2177472daca9c32df50879f2349a8342109b5568e07f58b43b08d26a3d8"
    ),
    "src/quantbot/ml/overwiner_after_min_policy.py": (
        "84448451dcc9135c603591ccd016973078b8c0c2f0370b4c254afce313b176d2"
    ),
    "docs/exec-plans/active/0060-overwiner-after-min-buy-sell-policy.md": (
        "36cca85389aeec3f17e708ff4b82a61a5b6e1c365294d72ecda89e444737f074"
    ),
    (
        "labs/results/overwiner-after-min-buy-sell/posthoc-20260705-v1/"
        "artifact-manifest.json"
    ): "2d49cc69277c4c1a2ee1a06bc912e71603527f4da03eeea75ae812fcbea2ab0b",
    "labs/results/overwiner-after-min-buy-sell/posthoc-20260705-v1/summary.json": (
        "8934b9c14b7e59d227cc2f2f9104045173860e3f4a940b38cea9f1599b5588e4"
    ),
}

ALLOWED_DIFFERENCES = (
    "campaign_id",
    "reporting.output_dir",
    "sell_policy.minimum_fit_episodes",
    "sell_policy.minimum_validation_episodes",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the support-adjusted, underpowered, post-hoc v2 diagnostic. "
            "It is permanently non-promotable and creates no order path."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _difference_paths(
    left: object,
    right: object,
    prefix: tuple[str, ...] = (),
) -> tuple[str, ...]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        keys = sorted({str(key) for key in left} | {str(key) for key in right})
        differences: list[str] = []
        for key in keys:
            if key not in left or key not in right:
                differences.append(".".join((*prefix, key)))
                continue
            differences.extend(
                _difference_paths(left[key], right[key], (*prefix, key))
            )
        return tuple(differences)
    if left != right:
        return (".".join(prefix),)
    return ()


def _expected_v2_config() -> dict[str, Any]:
    expected = copy.deepcopy(v1._load_config(V1_CONFIG))
    expected["campaign_id"] = V2_CAMPAIGN_ID
    reporting = _mapping(expected["reporting"], "reporting")
    reporting["output_dir"] = str(V2_OUTPUT_DIR)
    sell = _mapping(expected["sell_policy"], "sell policy")
    sell["minimum_fit_episodes"] = 200
    sell["minimum_validation_episodes"] = 60
    expected["reporting"] = reporting
    expected["sell_policy"] = sell
    return expected


def _verify_v1_immutable_linkage() -> None:
    for raw_path, expected in V1_IMMUTABLE_SHA256.items():
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"v2 requires the canonical v1 artifact: {path}")
        actual = v1._sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"canonical v1 immutable linkage changed: {path} "
                f"expected={expected} actual={actual}"
            )


def _normalized_v1_equivalent(config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(dict(config))
    reference = v1._load_config(V1_CONFIG)
    normalized["campaign_id"] = reference["campaign_id"]
    reporting = _mapping(normalized.get("reporting"), "reporting")
    reporting["output_dir"] = _mapping(reference["reporting"], "v1 reporting")[
        "output_dir"
    ]
    normalized["reporting"] = reporting
    sell = _mapping(normalized.get("sell_policy"), "sell policy")
    v1_sell = _mapping(reference["sell_policy"], "v1 sell policy")
    sell["minimum_fit_episodes"] = v1_sell["minimum_fit_episodes"]
    sell["minimum_validation_episodes"] = v1_sell["minimum_validation_episodes"]
    normalized["sell_policy"] = sell
    return normalized


def _load_config(path: Path) -> dict[str, Any]:
    _verify_v1_immutable_linkage()
    config = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "v2 config")
    expected = _expected_v2_config()
    differences = _difference_paths(config, expected)
    if differences:
        joined = ", ".join(differences)
        raise ValueError(f"v2 differs outside its four frozen adjustments: {joined}")
    reference = v1._load_config(V1_CONFIG)
    normalized = _normalized_v1_equivalent(config)
    if normalized != reference:
        raise ValueError("v2 does not normalize exactly to the canonical v1 contract")
    return config


def _support_adjustment() -> dict[str, object]:
    return {
        "variant": "support_adjusted_underpowered_posthoc_v2",
        "chosen_after_v1_support_was_observed": True,
        "v1_observed_july_fit_episodes": 243,
        "v1_observed_september_selection_episodes": 108,
        "v1_minimum_fit_episodes": 500,
        "v2_minimum_fit_episodes": 200,
        "v1_minimum_validation_episodes": 30,
        "v2_minimum_validation_episodes": 60,
        "never_promotable": True,
        "operational_action": "NO_TRADE",
        "canonical_v1_sha256": dict(V1_IMMUTABLE_SHA256),
    }


def _decorate_result_payload(path: Path, value: object) -> object:
    if path.name not in {v1.SELECTION_NAME, v1.SUMMARY_NAME}:
        return value
    if not isinstance(value, Mapping):
        raise TypeError("v2 selection and summary payloads must be mappings")
    payload: dict[str, object] = {str(key): item for key, item in value.items()}
    payload["protocol_variant"] = "support_adjusted_underpowered_posthoc_v2"
    payload["support_adjustment"] = _support_adjustment()
    payload["underpowered"] = True
    payload["post_hoc"] = True
    payload["never_promotable"] = True
    payload["operational_action"] = "NO_TRADE"
    payload["trade_authorized"] = False
    payload["deployment_ready"] = False
    if path.name == v1.SUMMARY_NAME:
        payload["underlying_v1_runner_status"] = payload.get("status")
        payload["status"] = V2_STATUS
    return payload


@contextmanager
def _v2_runtime_scope() -> Iterator[None]:
    original_source_hashes = v1._source_and_data_hashes
    original_write_json = v1._write_json

    def source_hashes(
        config_path: Path,
        inherited_path: Path,
        data: loader.CampaignData,
    ) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
        sources, data_hashes, archives = original_source_hashes(
            config_path, inherited_path, data
        )
        for source_path in (Path(__file__), V2_PLAN):
            sources[str(source_path)] = v1._sha256_file(source_path)
        return dict(sorted(sources.items())), data_hashes, archives

    def write_json(path: Path, value: object) -> None:
        original_write_json(path, _decorate_result_payload(path, value))

    v1._source_and_data_hashes = source_hashes
    v1._write_json = write_json
    try:
        yield
    finally:
        v1._source_and_data_hashes = original_source_hashes
        v1._write_json = original_write_json


def _run(
    config_path: Path,
    config: dict[str, Any],
    data: loader.CampaignData,
    out: Path,
    *,
    inherited_path: Path,
    smoke: bool,
) -> dict[str, Any]:
    with _v2_runtime_scope():
        v1._run_campaign(
            config_path,
            inherited_path,
            config,
            data,
            out,
            smoke=smoke,
        )
    return _mapping(
        json.loads((out / v1.SUMMARY_NAME).read_text(encoding="utf-8")),
        "v2 summary",
    )


def main() -> int:
    args = _parser().parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    config = _load_config(args.config)
    reporting = _mapping(config["reporting"], "reporting")
    canonical_out = Path(str(reporting["output_dir"]))
    if args.smoke and (args.out is None or args.out == canonical_out):
        raise SystemExit("smoke mode requires an explicit noncanonical --out directory")
    inherited_path = Path(str(_mapping(config["data"], "data")["inherited_config"]))
    inherited = loader._load_config(inherited_path)
    data = loader._load_campaign_data(inherited, args.workers)
    validation = v1._validate_data_contract(config, data)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALID_SUPPORT_ADJUSTED_UNDERPOWERED_V2_NO_TRAINING",
                    "campaign_id": config["campaign_id"],
                    "allowed_differences": list(ALLOWED_DIFFERENCES),
                    "support_adjustment": _support_adjustment(),
                    "never_promotable": True,
                    "operational_action": "NO_TRADE",
                    "validation": validation,
                },
                indent=2,
                sort_keys=True,
                default=str,
            ),
            flush=True,
        )
        return 0
    out = args.out or canonical_out
    out.mkdir(parents=True, exist_ok=False)
    result = _run(
        args.config,
        config,
        data,
        out,
        inherited_path=inherited_path,
        smoke=args.smoke,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "underlying_v1_runner_status": result.get(
                    "underlying_v1_runner_status"
                ),
                "campaign_id": result["campaign_id"],
                "never_promotable": result["never_promotable"],
                "operational_action": result["operational_action"],
                "output_dir": str(out),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

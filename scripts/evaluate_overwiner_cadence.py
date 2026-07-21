#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from quantbot.ml.overwiner_cadence import (
    FIXED_OPPORTUNITY_HURDLE,
    CadenceReplayResult,
    align_cadence_replay_data,
    calibrate_cadence_thresholds,
    evaluate_cadence_gate,
    load_timing_prediction_frame,
    replay_cadence,
    sha256_file,
)
from quantbot.ml.overwiner_set_target_store import OverWinerSetTargetStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate frozen December/January OverWiner cadence under one reserved "
            "capital slot. Research only; no order path."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/overwiner-cadence.research.yaml"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate frozen hashes/windows and stop before threshold calibration.",
    )
    return parser


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _sequence(value: object, name: str) -> list[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    return list(value)


def _load_config(path: Path) -> dict[str, Any]:
    config = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "configuration")
    if config.get("mode") != "research_only_no_orders":
        raise ValueError("cadence evaluation must use research_only_no_orders mode")
    safety = _mapping(config.get("safety"), "safety")
    required = {
        "research_only": True,
        "deployment_ready": False,
        "trade_authorized": False,
        "operational_action": "NO_TRADE",
        "no_mainnet_order_path": True,
        "december_threshold_uses_counts_only": True,
        "january_thresholds_frozen": True,
        "february_june_forbidden": True,
    }
    for key, expected in required.items():
        if safety.get(key) != expected:
            raise ValueError(f"unsafe cadence configuration: {key} must be {expected!r}")
    policy = _mapping(config.get("policy"), "policy")
    if float(policy.get("fixed_opportunity_hurdle", -1.0)) != FIXED_OPPORTUNITY_HURDLE:
        raise ValueError("cadence policy must preserve the strict 0.5 opportunity hurdle")
    if policy.get("invalid_execution_policy") != "abstain_no_fallback":
        raise ValueError("invalid execution evidence must abstain without pair fallback")
    return config


def _timestamp_ns(value: object) -> int:
    parsed = np.datetime64(str(value), "ns")
    if bool(np.isnat(parsed)):
        raise ValueError(f"invalid configured timestamp: {value}")
    return int(parsed.astype(np.int64))


def _validate_window(
    timestamps: np.ndarray,
    windows: Mapping[str, Any],
    prefix: str,
) -> None:
    expected_first = _timestamp_ns(windows[f"{prefix}_first_signal"])
    expected_last = _timestamp_ns(windows[f"{prefix}_last_signal"])
    if int(timestamps[0]) != expected_first or int(timestamps[-1]) != expected_last:
        raise ValueError(f"{prefix} prediction window does not match the frozen contract")


def _json_safe(value: object) -> object:
    if hasattr(value, "__dataclass_fields__"):
        return {
            name: _json_safe(getattr(value, name))
            for name in value.__dataclass_fields__
        }
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({str(key) for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _trade_rows(result: CadenceReplayResult) -> list[dict[str, object]]:
    return [asdict(trade) for trade in result.trades]


def main() -> int:
    args = _parser().parse_args()
    config = _load_config(args.config)
    inputs = _mapping(config["inputs"], "inputs")
    december = load_timing_prediction_frame(
        Path(str(inputs["december_predictions"])),
        expected_sha256=str(inputs["december_predictions_sha256"]),
    )
    january = load_timing_prediction_frame(
        Path(str(inputs["january_predictions"])),
        expected_sha256=str(inputs["january_predictions_sha256"]),
    )
    store_path = Path(str(inputs["set_target_store"]))
    manifest_hash = sha256_file(store_path / "manifest.json")
    if manifest_hash != str(inputs["set_target_manifest_sha256"]):
        raise ValueError("immutable set-target manifest SHA-256 mismatch")
    store = OverWinerSetTargetStore.open(store_path, verify_hashes=True)
    december_data = align_cadence_replay_data(december, store)
    january_data = align_cadence_replay_data(january, store)
    windows = _mapping(config["windows"], "windows")
    _validate_window(december.timestamps, windows, "december")
    _validate_window(january.timestamps, windows, "january")
    if december_data.count_data.calendar_days != 31 or january_data.count_data.calendar_days != 31:
        raise ValueError("frozen cadence partitions must each cover 31 complete UTC days")

    output_root = Path(str(config["results_dir"]))
    output = args.out or output_root / datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "resolved-config.json", config)
    hashes = {
        "december_predictions_sha256": december.source_sha256,
        "january_predictions_sha256": january.source_sha256,
        "set_target_manifest_sha256": manifest_hash,
    }
    _write_json(output / "input-hashes.json", hashes)
    if args.validate_only:
        _write_json(
            output / "summary.json",
            {
                "status": "VALIDATED_ONLY_NO_TRADE",
                "operational_action": "NO_TRADE",
                "trade_authorized": False,
                "hashes": hashes,
            },
        )
        return 0

    policy = _mapping(config["policy"], "policy")
    targets = [
        float(value)
        for value in _sequence(
            policy["target_trades_per_utc_day"], "target trades per UTC day"
        )
    ]
    calibrations = calibrate_cadence_thresholds(
        december_data.count_data,
        targets,
        maximum_exact_thresholds=int(policy["maximum_exact_thresholds"]),
        monotonicity_audit_points=int(policy["monotonicity_audit_points"]),
    )
    stresses = [
        float(value)
        for value in _sequence(
            policy["extra_round_trip_stress_bps"], "extra stress levels"
        )
    ]
    gate_config = _mapping(config["gate"], "gate")
    frontier_rows: list[dict[str, object]] = []
    results: list[dict[str, object]] = []
    passed_targets: list[float] = []
    for calibration in calibrations:
        december_result = replay_cadence(
            december_data,
            calibration.threshold,
            target_trades_per_utc_day=calibration.target_trades_per_utc_day,
            extra_stress_bps=stresses,
        )
        january_result = replay_cadence(
            january_data,
            calibration.threshold,
            target_trades_per_utc_day=calibration.target_trades_per_utc_day,
            extra_stress_bps=stresses,
        )
        gate = evaluate_cadence_gate(
            january_result,
            minimum_trades=int(gate_config["minimum_january_trades"]),
            maximum_drawdown_bps=float(gate_config["maximum_january_drawdown_bps"]),
            maximum_symbol_trade_share=float(
                gate_config["maximum_january_symbol_trade_share"]
            ),
            required_extra_stress_bps=float(
                gate_config["required_extra_stress_bps"]
            ),
        )
        if gate.passed:
            passed_targets.append(calibration.target_trades_per_utc_day)
        label = str(calibration.target_trades_per_utc_day).replace(".", "p")
        _write_csv(output / f"trades-december-target-{label}.csv", _trade_rows(december_result))
        _write_csv(output / f"trades-january-target-{label}.csv", _trade_rows(january_result))
        frontier_rows.append(
            {
                "target_trades_per_utc_day": calibration.target_trades_per_utc_day,
                "threshold": calibration.threshold,
                "december_trades": december_result.trade_count,
                "december_trades_per_day": december_result.trades_per_utc_day,
                "december_compounded_return_bps": december_result.compounded_return_bps,
                "january_trades": january_result.trade_count,
                "january_trades_per_day": january_result.trades_per_utc_day,
                "january_compounded_return_bps": january_result.compounded_return_bps,
                "january_maximum_drawdown_bps": january_result.maximum_drawdown_bps,
                "january_maximum_symbol_share": january_result.maximum_symbol_trade_share,
                "gate_passed": gate.passed,
                "gate_reasons": "|".join(gate.reasons),
            }
        )
        results.append(
            {
                "calibration": calibration,
                "december": december_result,
                "january": january_result,
                "january_gate": gate,
            }
        )

    unrestricted_december = replay_cadence(
        december_data, 0.0, extra_stress_bps=stresses
    )
    unrestricted_january = replay_cadence(
        january_data, 0.0, extra_stress_bps=stresses
    )
    _write_csv(output / "frontier.csv", frontier_rows)
    summary = {
        "campaign_id": config["campaign_id"],
        "status": (
            "HISTORICAL_CADENCE_SUPPORTED_RESEARCH_ONLY_NO_TRADE"
            if passed_targets
            else "NO_CADENCE_SUPPORTED_NO_TRADE"
        ),
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "highest_supported_target_trades_per_day": max(passed_targets, default=None),
        "frontier": results,
        "unrestricted_0p5_opportunity_hurdle_diagnostic": {
            "december": unrestricted_december,
            "january": unrestricted_january,
        },
        "frozen_inputs": hashes,
        "limitations": [
            "Thresholds use December trade counts only; January rules are unchanged.",
            "January is consumed development evidence and cannot authorize trading.",
            "February-June is neither loaded nor scored by this evaluator.",
            "No cadence result creates a paper, testnet, or mainnet order path.",
        ],
    }
    _write_json(output / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

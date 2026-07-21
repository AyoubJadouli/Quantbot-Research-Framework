#!/usr/bin/env python3
"""Reproduce the development-only OverWiner joint-scenario comparison.

This command deliberately requires an explicit acknowledgement before it reads
the consumed February-June targets.  Its JSON is research evidence only and can
never authorize a strategy, paper order, testnet order, or mainnet order.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from quantbot.ml.overwiner_joint import (
    DEFAULT_SCENARIO_COUNT,
    SCORE_FIELD_NAMES,
    JointEvaluationConfig,
    JointProperScores,
    copula_average_correlation,
    evaluate_joint_scenarios,
    fit_gaussian_copula,
    gaussian_copula_pit_scenarios,
    independent_latin_pit_scenarios,
    nonoverlapping_hourly_indices,
)
from quantbot.ml.overwiner_model import EXIT_HORIZONS_MINUTES, PAIR_COUNT

DEFAULT_RUN_DIR = Path("labs/results/overwiner-causal-training/full-20260702-v1")
DEFAULT_DATASET_DIR = Path("data/processed/overwiner-15m-1m")
ONE_MINUTE_NS = 60_000_000_000


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a deterministic 64-atom Ledoit-Wolf Gaussian copula against "
            "independent OverWiner quantiles. Development evidence only; no order path."
        )
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--seed", type=int, default=20260702)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument(
        "--out",
        type=Path,
        help="Optional JSON destination. Without this option, JSON is printed only.",
    )
    parser.add_argument(
        "--acknowledge-consumed-test",
        action="store_true",
        help=(
            "Required acknowledgement that January and February-June are consumed "
            "development evidence and cannot become a pristine promotion holdout."
        ),
    )
    return parser


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return cast(dict[str, Any], value)


def _int_value(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _load_json(path: Path) -> dict[str, Any]:
    return _mapping(json.loads(path.read_text(encoding="utf-8")), str(path))


def _load_predictions(path: Path) -> dict[str, NDArray[np.generic]]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"timestamps_ns", "net_quantiles_bps"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing prediction arrays: {sorted(missing)}")
        return {name: np.array(archive[name], copy=True) for name in required}


def _range_indices(splits: dict[str, Any], name: str) -> tuple[int, int]:
    item = _mapping(splits.get(name), f"split {name}")
    start = _int_value(item.get("start_index"), f"{name}.start_index")
    stop = _int_value(item.get("stop_index_exclusive"), f"{name}.stop_index_exclusive")
    if start < 0 or stop <= start:
        raise ValueError(f"split {name} has invalid indices")
    return start, stop


def _validate_prediction_split(
    predictions: dict[str, NDArray[np.generic]],
    *,
    dataset_timestamps: NDArray[np.int64],
    start: int,
    stop: int,
    name: str,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    timestamps = np.asarray(predictions["timestamps_ns"])
    quantiles = np.asarray(predictions["net_quantiles_bps"], dtype=np.float64)
    expected_rows = stop - start
    expected_shape = (
        expected_rows,
        PAIR_COUNT,
        len(EXIT_HORIZONS_MINUTES),
        7,
    )
    if timestamps.dtype != np.dtype("int64") or timestamps.shape != (expected_rows,):
        raise ValueError(f"{name} timestamps do not match its declared split")
    if quantiles.shape != expected_shape or not np.isfinite(quantiles).all():
        raise ValueError(f"{name} quantiles do not match the OverWiner schema")
    if not np.array_equal(timestamps, dataset_timestamps[start:stop]):
        raise ValueError(f"{name} prediction timestamps do not align with the dataset")
    return timestamps, quantiles


def _score_payload(scores: JointProperScores) -> dict[str, float | int]:
    return cast(dict[str, float | int], asdict(scores))


def _aggregate_scores(rows: list[JointProperScores]) -> dict[str, float | int]:
    if not rows:
        raise ValueError("cannot aggregate an empty score list")
    return {
        "horizons": len(rows),
        "scored_horizon_rows": int(sum(item.rows for item in rows)),
        **{
            name: float(np.mean([getattr(item, name) for item in rows]))
            for name in SCORE_FIELD_NAMES
        },
    }


def _numeric_delta(
    baseline: dict[str, float | int], candidate: dict[str, float | int]
) -> dict[str, float]:
    result: dict[str, float] = {}
    for name in SCORE_FIELD_NAMES:
        baseline_value = float(baseline[name])
        candidate_value = float(candidate[name])
        result[name] = candidate_value - baseline_value
    return result


def _evaluate_phase(
    *,
    calibration_quantiles: NDArray[np.float64],
    calibration_outcomes: NDArray[np.float64],
    evaluation_quantiles: NDArray[np.float64],
    evaluation_outcomes: NDArray[np.float64],
    config: JointEvaluationConfig,
    seed_offset: int,
) -> dict[str, object]:
    baseline_scores: list[JointProperScores] = []
    copula_scores: list[JointProperScores] = []
    horizons: list[dict[str, object]] = []

    for horizon_index, horizon_minutes in enumerate(EXIT_HORIZONS_MINUTES):
        horizon_seed = config.seed + seed_offset + 100 * horizon_index
        calibration_q = calibration_quantiles[:, :, horizon_index]
        calibration_y = calibration_outcomes[:, :, horizon_index]
        evaluation_q = evaluation_quantiles[:, :, horizon_index]
        evaluation_y = evaluation_outcomes[:, :, horizon_index]

        baseline_pit = independent_latin_pit_scenarios(
            scenario_count=config.scenario_count,
            seed=horizon_seed,
            epsilon=config.pit_epsilon,
        )
        fitted = fit_gaussian_copula(calibration_q, calibration_y, config=config)
        # Named stream offset keeps the baseline and copula draws deterministic and distinct.
        copula_pit = gaussian_copula_pit_scenarios(
            fitted,
            scenario_count=config.scenario_count,
            seed=horizon_seed + 3,
            epsilon=config.pit_epsilon,
        )
        baseline = evaluate_joint_scenarios(evaluation_q, evaluation_y, baseline_pit, config=config)
        copula = evaluate_joint_scenarios(evaluation_q, evaluation_y, copula_pit, config=config)
        baseline_scores.append(baseline)
        copula_scores.append(copula)
        horizons.append(
            {
                "horizon_minutes": horizon_minutes,
                "calibration_rows": len(calibration_q),
                "evaluation_rows": len(evaluation_q),
                "latent_average_off_diagonal_correlation": copula_average_correlation(fitted),
                "independent_quantiles": _score_payload(baseline),
                "gaussian_copula": _score_payload(copula),
                "candidate_minus_baseline": _numeric_delta(
                    _score_payload(baseline), _score_payload(copula)
                ),
            }
        )

    baseline_aggregate = _aggregate_scores(baseline_scores)
    copula_aggregate = _aggregate_scores(copula_scores)
    return {
        "horizons": horizons,
        "aggregate_equal_weight_over_horizons": {
            "independent_quantiles": baseline_aggregate,
            "gaussian_copula": copula_aggregate,
            "candidate_minus_baseline": _numeric_delta(baseline_aggregate, copula_aggregate),
        },
    }


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("evaluation output contains a non-finite number")
        return number
    return value


def run(args: argparse.Namespace) -> dict[str, object]:
    if not bool(args.acknowledge_consumed_test):
        raise ValueError(
            "refusing to read consumed test targets without --acknowledge-consumed-test"
        )
    run_dir = cast(Path, args.run_dir)
    dataset_dir = cast(Path, args.dataset_dir)
    splits = _load_json(run_dir / "splits.json")
    validation_start, validation_stop = _range_indices(splits, "policy_validation")
    test_start, test_stop = _range_indices(splits, "locked_test")

    dataset_timestamps = np.load(dataset_dir / "timestamps.npy", mmap_mode="r")
    if dataset_timestamps.dtype != np.dtype("int64") or dataset_timestamps.ndim != 1:
        raise ValueError("dataset timestamps do not use the required int64 schema")
    validation_predictions = _load_predictions(run_dir / "predictions-validation.npz")
    test_predictions = _load_predictions(run_dir / "predictions-locked-test.npz")
    validation_timestamps, validation_quantiles = _validate_prediction_split(
        validation_predictions,
        dataset_timestamps=dataset_timestamps,
        start=validation_start,
        stop=validation_stop,
        name="validation",
    )
    test_timestamps, test_quantiles = _validate_prediction_split(
        test_predictions,
        dataset_timestamps=dataset_timestamps,
        start=test_start,
        stop=test_stop,
        name="test",
    )
    target_path = dataset_dir / "targets" / "terminal_net_bps.npy"
    terminal_target = np.load(target_path, mmap_mode="r")
    expected_target_shape = (
        len(dataset_timestamps),
        PAIR_COUNT,
        len(EXIT_HORIZONS_MINUTES),
    )
    if terminal_target.shape != expected_target_shape:
        raise ValueError("terminal target does not match the OverWiner schema")
    validation_outcomes = np.asarray(
        terminal_target[validation_start:validation_stop], dtype=np.float64
    )
    test_outcomes = np.asarray(terminal_target[test_start:test_stop], dtype=np.float64)

    config = JointEvaluationConfig(
        scenario_count=DEFAULT_SCENARIO_COUNT,
        seed=int(args.seed),
        evaluation_batch_size=int(args.batch_size),
    )
    full_validation_hourly = nonoverlapping_hourly_indices(
        validation_timestamps,
        spacing_minutes=config.nonoverlap_minutes,
        offset_minutes=config.nonoverlap_offset_minutes,
    )
    test_hourly = nonoverlapping_hourly_indices(
        test_timestamps,
        spacing_minutes=config.nonoverlap_minutes,
        offset_minutes=config.nonoverlap_offset_minutes,
    )

    validation_start_day = validation_timestamps[0].astype("datetime64[ns]").astype("datetime64[D]")
    nested_cut = (
        (validation_start_day + np.timedelta64(20, "D")).astype("datetime64[ns]").astype(np.int64)
    )
    calibration_candidates = np.flatnonzero(
        validation_timestamps < nested_cut - config.nonoverlap_minutes * ONE_MINUTE_NS
    )
    nested_calibration = calibration_candidates[
        config.nonoverlap_offset_minutes :: config.nonoverlap_minutes
    ]
    development_candidates = np.flatnonzero(validation_timestamps >= nested_cut)
    nested_development = development_candidates[
        config.nonoverlap_offset_minutes :: config.nonoverlap_minutes
    ]
    if min(len(nested_calibration), len(nested_development), len(test_hourly)) < 2:
        raise ValueError("not enough non-overlapping rows for joint evaluation")

    payload: dict[str, object] = {
        "schema": "overwiner-joint-development-evaluation-v1",
        "development_only": True,
        "research_only": True,
        "trade_authorized": False,
        "operational_action": "NO_TRADE",
        "method": {
            "candidate": "per-horizon Ledoit-Wolf Gaussian copula over PIT residuals",
            "baseline": "independent Latin-hypercube seven-quantile distribution",
            "scenario_count": config.scenario_count,
            "antithetic_candidate_scenarios": True,
            "cash_action_net_bps": 0.0,
            "selector": "argmax predicted q10; diagnostic only",
            "target_clip_bps": config.target_clip_bps,
            "regret_nominal_coverage": config.regret_coverage,
            "nonoverlap_minutes": config.nonoverlap_minutes,
            "nonoverlap_offset_minutes": config.nonoverlap_offset_minutes,
            "seed": config.seed,
        },
        "disclosures": [
            "January was already adaptively reused by the causal campaign.",
            "February-June is consumed development evidence, not a pristine holdout.",
            "Inspecting this comparison adds another model-development choice.",
            "The distributional model was trained on targets winsorized to +/-500 bps.",
            "Targets include 21 bps round-trip cost but no spread, slippage, or fill uncertainty.",
            "Aggregate score improvement cannot override failed tail calibration or NO_TRADE.",
            "A new prospective paper period is required for any promotion claim.",
        ],
        "artifacts": {
            "run_dir": str(run_dir),
            "dataset_dir": str(dataset_dir),
            "validation_prediction_rows": len(validation_timestamps),
            "test_prediction_rows": len(test_timestamps),
        },
        "nested_january_development": _evaluate_phase(
            calibration_quantiles=validation_quantiles[nested_calibration],
            calibration_outcomes=validation_outcomes[nested_calibration],
            evaluation_quantiles=validation_quantiles[nested_development],
            evaluation_outcomes=validation_outcomes[nested_development],
            config=config,
            seed_offset=0,
        ),
        "consumed_february_june_diagnostic": _evaluate_phase(
            calibration_quantiles=validation_quantiles[full_validation_hourly],
            calibration_outcomes=validation_outcomes[full_validation_hourly],
            evaluation_quantiles=test_quantiles[test_hourly],
            evaluation_outcomes=test_outcomes[test_hourly],
            config=config,
            seed_offset=10,
        ),
    }
    return cast(dict[str, object], _json_safe(payload))


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    try:
        payload = run(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is None:
        print(rendered, end="")
    else:
        output = cast(Path, args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

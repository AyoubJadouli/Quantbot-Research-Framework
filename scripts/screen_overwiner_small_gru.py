#!/usr/bin/env python3
"""Run one post-hoc, research-only small-GRU check before December."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantbot.ml.overwiner import TrainOnlyRobustScaler
from quantbot.ml.overwiner_architecture_screen import (
    ArchitectureScreenConfig,
    cash_aware_regret_bps,
    validation_lattice_positions,
)
from quantbot.ml.overwiner_architecture_stats import (
    ArchitectureFoldStatistics,
    ArchitectureFutilityDecision,
    evaluate_architecture_futility,
)
from quantbot.ml.overwiner_small_gru import (
    MAXIMUM_TRAINABLE_PARAMETERS,
    SmallGRUConfig,
    SmallGRUExpectedNet,
    trainable_parameter_count,
)
from scripts import screen_overwiner_architectures as base  # noqa: E402

MODEL_NAME = "small_gru"
EXPECTED_PARAMETER_COUNT = 13_696
REFERENCE_CONFIG_PATH = Path("config/overwiner-architecture-screen.research.yaml")
REFERENCE_SUMMARY_PATH = Path(
    "labs/results/overwiner-architecture-screen/full-20260703-v1/summary.json"
)
SOURCE_PATHS = (
    Path(__file__),
    Path("src/quantbot/ml/overwiner_small_gru.py"),
    Path("scripts/screen_overwiner_architectures.py"),
    Path("src/quantbot/ml/overwiner_architecture_screen.py"),
    Path("src/quantbot/ml/overwiner_architecture_stats.py"),
    Path("src/quantbot/ml/overwiner.py"),
    Path("src/quantbot/ml/overwiner_action_utility.py"),
    Path("src/quantbot/ml/overwiner_model.py"),
)
COMMON_REFERENCE_KEYS = (
    "mode",
    "base_dataset_dir",
    "action_price_store_dir",
    "safety",
    "prefix",
    "folds",
    "data",
    "training",
    "loss",
    "validation",
    "reporting",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Test one frozen 13,696-parameter GRU on three pre-December folds. "
            "This post-hoc research command has no broker or order path."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/overwiner-small-gru-screen.research.yaml"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-fit-samples", type=int)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--validate-only", action="store_true")
    return parser


def _load_config(path: Path) -> dict[str, Any]:
    config = base._mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    reference = base._load_config(REFERENCE_CONFIG_PATH)
    for key in COMMON_REFERENCE_KEYS:
        if config.get(key) != reference.get(key):
            raise ValueError(f"small-GRU common contract differs from Plan0050: {key}")
    if config.get("campaign_id") != "overwiner_small_gru_posthoc_screen_v1":
        raise ValueError("small-GRU campaign ID changed")
    if config.get("results_dir") != "labs/results/overwiner-small-gru-screen":
        raise ValueError("small-GRU results directory changed")
    expected_post_hoc: dict[str, object] = {
        "selected_after_plan0050_results": True,
        "exploratory_only": True,
        "confirmation_required_for_any_positive_diagnostic": True,
        "comparison_reference": "Plan0050",
    }
    if base._mapping(config.get("post_hoc"), "post_hoc") != expected_post_hoc:
        raise ValueError("small-GRU post-hoc contract changed")
    expected_model: dict[str, object] = {
        "pair_embedding_size": 4,
        "hidden_size": 32,
        "context_size": 32,
        "recurrent_layers": 1,
        "factor_rank": 16,
        "expected_parameter_count": EXPECTED_PARAMETER_COUNT,
        "parameter_cap_exclusive": MAXIMUM_TRAINABLE_PARAMETERS,
    }
    if base._mapping(config.get("small_gru"), "small_gru") != expected_model:
        raise ValueError("small-GRU architecture contract changed")
    return config


def _source_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in SOURCE_PATHS:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"small-GRU source is missing: {resolved}")
        hashes[str(resolved)] = base._sha256_file(resolved)
    return hashes


def _configuration_hashes(config_path: Path) -> dict[str, str]:
    return {
        str(config_path.resolve()): base._sha256_file(config_path.resolve()),
        str(REFERENCE_CONFIG_PATH.resolve()): base._sha256_file(
            REFERENCE_CONFIG_PATH.resolve()
        ),
    }


def _manifest_hashes(config: Mapping[str, object]) -> dict[str, str]:
    paths = (
        Path(str(config["base_dataset_dir"])) / "array-manifest.json",
        Path(str(config["action_price_store_dir"])) / "manifest.json",
    )
    return {str(path.resolve()): base._sha256_file(path.resolve()) for path in paths}


def _array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        contiguous = np.ascontiguousarray(values)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(json.dumps(list(contiguous.shape)).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _coordinate_hash(data: base.ScreenData) -> str:
    return _array_digest(
        data.coordinates.action_ids,
        data.coordinates.entry_delay_minutes,
        data.coordinates.exit_offset_minutes,
        data.coordinates.normalized,
    )


def _model_config(config: Mapping[str, object]) -> SmallGRUConfig:
    training = base._mapping(config.get("training"), "training")
    data = base._mapping(config.get("data"), "data")
    return SmallGRUConfig(
        seed=int(training["seed"]),
        context_dropout=float(training["dropout"]),
        target_scale_bps=float(data["target_scale_bps"]),
    )


def _loss_config(config: Mapping[str, object]) -> ArchitectureScreenConfig:
    training = base._mapping(config.get("training"), "training")
    data = base._mapping(config.get("data"), "data")
    loss = base._mapping(config.get("loss"), "loss")
    return ArchitectureScreenConfig(
        seed=int(training["seed"]),
        dropout=float(training["dropout"]),
        target_scale_bps=float(data["target_scale_bps"]),
        target_clip_bps=float(data["target_clip_bps"]),
        absolute_weight=float(loss["absolute_weight"]),
        pair_centered_weight=float(loss["pair_centered_weight"]),
        action_centered_weight=float(loss["action_centered_weight"]),
    )


def _decision_payload(decision: ArchitectureFutilityDecision) -> dict[str, object]:
    return asdict(decision)


def _terminal_status(*, smoke: bool, diagnostic_passed: bool) -> str:
    if smoke:
        return "SMOKE_COMPLETED_NO_INTERPRETATION"
    if diagnostic_passed:
        return "EXPLORATORY_SMALL_GRU_SIGNAL_REQUIRES_PREDECLARED_CONFIRMATION"
    return "EXPLORATORY_SMALL_GRU_REJECTED"


def _strict_checkpoint_replay(
    path: Path,
    *,
    config: SmallGRUConfig,
    data: base.ScreenData,
) -> None:
    payload = cast(
        dict[str, Any],
        torch.load(path, map_location="cpu", weights_only=False),
    )
    model = SmallGRUExpectedNet(config, data.coordinates)
    model.load_state_dict(cast(dict[str, torch.Tensor], payload["state_dict"]), strict=True)
    if trainable_parameter_count(model) != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("checkpoint replay parameter count changed")
    for name, value in model.state_dict().items():
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"checkpoint state is non-finite: {name}")
    for key in ("scaler_median", "scaler_scale"):
        value = cast(torch.Tensor, payload[key])
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"checkpoint {key} is non-finite")


def _reference_evidence() -> dict[str, object]:
    reference = base._read_json(REFERENCE_SUMMARY_PATH, "Plan0050 summary")
    if reference.get("status") != "NO_SUPPORTED_ARCHITECTURE":
        raise ValueError("Plan0050 reference no longer records its frozen rejection")
    if (
        reference.get("december_opened") is not False
        or reference.get("january_opened") is not False
    ):
        raise ValueError("Plan0050 reference has an invalid later-period boundary")
    return {
        "path": str(REFERENCE_SUMMARY_PATH),
        "sha256": base._sha256_file(REFERENCE_SUMMARY_PATH),
        "status": reference["status"],
        "survivor": reference.get("survivor"),
    }


def main() -> int:
    args = _parser().parse_args()
    started = datetime.now(UTC)
    monotonic_start = time.monotonic()
    config = _load_config(args.config)
    folds = base._folds(config)
    data = base._load_data(config)
    validation = base._validate_data(data, config, folds)
    prefix_hashes = base._prefix_hashes(data)
    reference_evidence = _reference_evidence()
    source_hashes = _source_hashes()
    configuration_hashes = _configuration_hashes(args.config)
    manifest_hashes = _manifest_hashes(config)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALID_POSTHOC_SMALL_GRU_PREDECEMBER_PREFIX",
                    "validation": validation,
                    "parameter_count": EXPECTED_PARAMETER_COUNT,
                    "prefix_hashes": prefix_hashes,
                    "reference": reference_evidence,
                    "operational_action": "NO_TRADE",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    training = base._mapping(config.get("training"), "training")
    configured_samples = int(training["fit_samples_per_fold"])
    configured_epochs = int(training["epochs"])
    fit_samples = (
        configured_samples
        if args.max_fit_samples is None
        else min(configured_samples, args.max_fit_samples)
    )
    epochs = (
        configured_epochs
        if args.max_epochs is None
        else min(configured_epochs, args.max_epochs)
    )
    fold_count = len(folds) if args.max_folds is None else min(len(folds), args.max_folds)
    if fit_samples < 2 or epochs < 1 or fold_count < 1:
        raise ValueError("smoke overrides must preserve positive work")
    active_folds = folds[:fold_count]
    smoke = (
        fit_samples != configured_samples
        or epochs != configured_epochs
        or fold_count != len(folds)
    )
    torch.set_num_threads(int(training["torch_threads"]))
    device = torch.device(str(training["device"]))
    if device.type != "cpu":
        raise ValueError("small-GRU exploratory screen is CPU-only")
    output = args.out or Path(str(config["results_dir"])) / started.strftime(
        "run-%Y%m%dT%H%M%SZ"
    )
    output.mkdir(parents=True, exist_ok=False)
    base._write_json(output / "resolved-config.json", config)
    resolved_config_hash = base._sha256_file(output / "resolved-config.json")
    base._write_json(output / "prefix-hashes.json", prefix_hashes)
    base._write_json(output / "validation.json", validation)
    base._write_json(output / "source-hashes.json", source_hashes)
    base._write_json(output / "configuration-hashes.json", configuration_hashes)
    base._write_json(output / "dataset-manifest-hashes.json", manifest_hashes)

    model_config = _model_config(config)
    loss_config = _loss_config(config)
    data_raw = base._mapping(config.get("data"), "data")
    seed = int(training["seed"])
    batch_size = int(training["batch_size"])
    histories: list[dict[str, object]] = []
    fold_statistics: list[ArchitectureFoldStatistics] = []
    fold_payloads: list[dict[str, object]] = []
    checkpoint_hashes: dict[str, str] = {}
    coordinate_hash = _coordinate_hash(data)
    for fold in active_folds:
        scaler = TrainOnlyRobustScaler.fit(
            data.features,
            np.arange(fold.fit_start, fold.fit_stop, dtype=np.int64),
            availability=data.availability,
        )
        fit_positions = base._fit_positions(fold, sample_count=fit_samples, seed=seed)
        baseline = base._constant_baseline(
            data,
            fit_positions,
            batch_size=batch_size,
            target_clip_bps=loss_config.target_clip_bps,
        )
        validation_positions = validation_lattice_positions(
            fold.validation_start,
            fold.validation_stop,
        )
        targets = base._target_surfaces(data, validation_positions)
        baseline_predictions = np.broadcast_to(baseline[None], targets.shape).astype(
            np.float32,
            copy=False,
        )
        baseline_metrics = base._surface_metrics(
            baseline_predictions,
            targets,
            loss_config,
        )
        baseline_regret = cash_aware_regret_bps(
            baseline_predictions,
            targets,
            additional_friction_bps=float(data_raw["additional_friction_bps"]),
        )

        torch.manual_seed(seed)
        np.random.seed(seed)
        model = SmallGRUExpectedNet(model_config, data.coordinates).to(device)
        parameters = trainable_parameter_count(model)
        if parameters != EXPECTED_PARAMETER_COUNT or parameters >= MAXIMUM_TRAINABLE_PARAMETERS:
            raise RuntimeError("small-GRU parameter contract changed")
        histories.extend(
            base._train_model(
                model,
                data,
                scaler,
                fit_positions,
                architecture=MODEL_NAME,
                fold_id=fold.fold_id,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=float(training["learning_rate"]),
                weight_decay=float(training["weight_decay"]),
                gradient_clip=float(training["gradient_clip"]),
                seed=seed,
                loss_config=loss_config,
                device=device,
            )
        )
        predictions = base._predict(
            model,
            data,
            scaler,
            validation_positions,
            batch_size=batch_size,
            device=device,
        )
        candidate_metrics = base._surface_metrics(predictions, targets, loss_config)
        candidate_regret = cash_aware_regret_bps(
            predictions,
            targets,
            additional_friction_bps=float(data_raw["additional_friction_bps"]),
        )
        timestamps = np.asarray(data.timestamps[validation_positions], dtype=np.int64)
        fold_statistics.append(
            ArchitectureFoldStatistics(
                fold_id=fold.fold_id,
                candidate_total_loss=candidate_metrics["total"],
                baseline_total_loss=baseline_metrics["total"],
                candidate_pair_centered_mse=candidate_metrics["pair_centered_mse"],
                baseline_pair_centered_mse=baseline_metrics["pair_centered_mse"],
                candidate_action_centered_mse=candidate_metrics[
                    "action_centered_mse"
                ],
                baseline_action_centered_mse=baseline_metrics[
                    "action_centered_mse"
                ],
                timestamps_ns=timestamps,
                candidate_cash_aware_regret_bps=candidate_regret,
                baseline_cash_aware_regret_bps=baseline_regret,
            )
        )
        fit_position_hash = _array_digest(fit_positions)
        validation_position_hash = _array_digest(validation_positions)
        scaler_hash = _array_digest(scaler.median, scaler.scale)
        candidate_cash_rate = float(
            np.mean(np.max(predictions.reshape(len(predictions), -1), axis=1) <= 10.0)
        )
        baseline_cash_rate = float(
            np.mean(
                np.max(baseline_predictions.reshape(len(predictions), -1), axis=1)
                <= 10.0
            )
        )
        fold_payloads.append(
            {
                "fold": fold.to_dict(),
                "fit_samples": len(fit_positions),
                "fit_position_sha256": fit_position_hash,
                "validation_lattice_decisions": len(validation_positions),
                "validation_position_sha256": validation_position_hash,
                "validation_first_decision_row": int(validation_positions[0]),
                "validation_last_decision_row": int(validation_positions[-1]),
                "validation_max_target_row": int(
                    validation_positions[-1]
                    + int(data.coordinates.exit_offset_minutes.max())
                ),
                "candidate_metrics": candidate_metrics,
                "baseline_metrics": baseline_metrics,
                "candidate_mean_cash_aware_regret_bps": float(candidate_regret.mean()),
                "baseline_mean_cash_aware_regret_bps": float(baseline_regret.mean()),
                "candidate_cash_rate": candidate_cash_rate,
                "baseline_cash_rate": baseline_cash_rate,
            }
        )
        checkpoint = {
            "model_name": MODEL_NAME,
            "model_metadata": model.metadata(),
            "fold": fold.to_dict(),
            "state_dict": {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            },
            "scaler_median": torch.from_numpy(np.array(scaler.median, copy=True)),
            "scaler_scale": torch.from_numpy(np.array(scaler.scale, copy=True)),
            "scaler_clip": scaler.clip,
            "scaler_sha256": scaler_hash,
            "fit_samples": len(fit_positions),
            "fit_position_sha256": fit_position_hash,
            "validation_position_sha256": validation_position_hash,
            "epochs": epochs,
            "parameter_count": parameters,
            "resolved_configuration": config,
            "resolved_configuration_sha256": resolved_config_hash,
            "source_hashes": source_hashes,
            "configuration_hashes": configuration_hashes,
            "dataset_manifest_hashes": manifest_hashes,
            "prefix_hashes": prefix_hashes,
            "action_coordinate_sha256": coordinate_hash,
            "symbols": list(data.symbols),
            "feature_names": list(data.feature_names),
            "hard_prefix_ceiling_exclusive": base.HARD_PREFIX_CEILING,
            "base_round_trip_cost_bps": float(data_raw["base_round_trip_cost_bps"]),
            "additional_friction_bps": float(data_raw["additional_friction_bps"]),
            "loss": dict(cast(Mapping[str, object], config["loss"])),
            "optimizer": {
                "name": "AdamW",
                "learning_rate": float(training["learning_rate"]),
                "weight_decay": float(training["weight_decay"]),
                "gradient_clip": float(training["gradient_clip"]),
            },
            "seed": seed,
            "research_only": True,
            "post_hoc_exploratory_only": True,
            "eligible_for_architecture_screen": False,
            "trade_authorized": False,
            "operational_action": "NO_TRADE",
            "december_opened": False,
            "january_opened": False,
        }
        checkpoint_path = output / f"checkpoint-{fold.fold_id}-{MODEL_NAME}.pt"
        torch.save(checkpoint, checkpoint_path)
        _strict_checkpoint_replay(checkpoint_path, config=model_config, data=data)
        checkpoint_hashes[checkpoint_path.name] = base._sha256_file(checkpoint_path)
        del model, predictions

    base._write_csv(output / "training-history.csv", histories)
    if _source_hashes() != source_hashes:
        raise RuntimeError("small-GRU source changed while the campaign was running")
    if _configuration_hashes(args.config) != configuration_hashes:
        raise RuntimeError("small-GRU configuration changed while the campaign was running")
    if _manifest_hashes(config) != manifest_hashes:
        raise RuntimeError("dataset manifests changed while the campaign was running")

    decision: ArchitectureFutilityDecision | None = None
    if not smoke:
        decision = evaluate_architecture_futility(fold_statistics)
    status = _terminal_status(
        smoke=smoke,
        diagnostic_passed=bool(decision is not None and decision.passed),
    )
    summary = {
        "campaign_id": config["campaign_id"],
        "status": status,
        "research_only": True,
        "post_hoc_exploratory_only": True,
        "eligible_for_architecture_screen": False,
        "trade_authorized": False,
        "deployment_ready": False,
        "operational_action": "NO_TRADE",
        "hard_prefix_ceiling_exclusive": base.HARD_PREFIX_CEILING,
        "december_opened": False,
        "january_opened": False,
        "smoke": smoke,
        "active_fit_samples_per_fold": fit_samples,
        "active_epochs": epochs,
        "active_fold_count": fold_count,
        "model": MODEL_NAME,
        "model_metadata": SmallGRUExpectedNet(model_config, data.coordinates).metadata(),
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "fold_results": fold_payloads,
        "counterfactual_plan0050_futility_decision": (
            None if decision is None else _decision_payload(decision)
        ),
        "diagnostic_passed": bool(decision is not None and decision.passed),
        "requires_predeclared_confirmation": True,
        "plan0050_reference": reference_evidence,
        "checkpoint_sha256": checkpoint_hashes,
        "resolved_configuration_sha256": resolved_config_hash,
        "source_hashes": source_hashes,
        "configuration_hashes": configuration_hashes,
        "dataset_manifest_hashes": manifest_hashes,
        "prefix_hashes": prefix_hashes,
        "action_coordinate_sha256": coordinate_hash,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.monotonic() - monotonic_start,
        "limitations": [
            "The model was requested after Plan0050 results and is post-hoc exploratory only.",
            "The old gate is reported only as a counterfactual diagnostic.",
            "A favorable result requires a separately predeclared untouched confirmation.",
            "No result grants paper, testnet, or mainnet authority.",
        ],
    }
    base._write_json(output / "summary.json", summary)
    print(
        f"status={status} diagnostic_passed={summary['diagnostic_passed']} "
        f"operational_action=NO_TRADE output={output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

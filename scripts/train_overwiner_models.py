#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml

from quantbot.ml.overwiner import OverWinerArrayStore, TrainOnlyRobustScaler
from quantbot.ml.overwiner_campaign import (
    IndexRange,
    backtest_result_payload,
    fee_stress_metrics,
    freeze_stress_robust_policy,
    make_campaign_splits,
    prediction_frame_from_outputs,
)
from quantbot.ml.overwiner_model import (
    EXIT_HORIZONS_MINUTES,
    Architecture,
    OverWinerLossConfig,
    OverWinerModelConfig,
    OverWinerSequenceModel,
)
from quantbot.ml.overwiner_realtime import canonical_schema_sha256
from quantbot.ml.overwiner_training import (
    StatefulTrainingConfig,
    build_optimizer,
    evaluate_stateful_loss,
    predict_statefully,
    quantile_coverage_metrics,
    recurrent_state_to_cpu,
    replay_state,
    seed_everything,
    state_dict_to_cpu,
    train_stateful_epoch,
)
from quantbot.ml.overwiner_validation import (
    BacktestResult,
    CandidateEvaluation,
    FrozenPolicy,
    PolicyCandidate,
    SelectionConstraints,
    ValidationSelection,
    backtest_fixed_horizon,
    binary_calibration_metrics,
    policy_candidate_grid,
    select_policy_on_validation,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the bounded, leakage-resistant OverWiner causal model campaign. "
            "Research/paper evidence only; this command has no order path."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/overwiner-training.research.yaml"),
    )
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-trials", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument(
        "--final-seeds",
        type=int,
        help="Use the first N declared final seeds (useful for a selection-only smoke run).",
    )
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="Stop before reading or scoring the locked February-June test targets.",
    )
    return parser


def _load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("training configuration must be a mapping")
    return cast(dict[str, Any], raw)


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return cast(dict[str, Any], value)


def _sequence(value: object, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _int_value(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _float_value(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(payload.encode()).hexdigest()


def _verify_dataset_provenance(
    path: Path,
    *,
    dataset_dir: Path,
    store: OverWinerArrayStore,
) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    provenance = _mapping(raw, "dataset provenance manifest")
    provenance_config = _mapping(provenance.get("config", {}), "provenance config")
    cost = _float_value(provenance_config.get("round_trip_cost_bps"), "provenance round-trip cost")
    if cost != 21.0:
        raise ValueError("dataset targets must include exactly 21 bps round-trip cost")
    array_store = provenance.get("array_store")
    if not isinstance(array_store, str) or Path(array_store).resolve() != dataset_dir.resolve():
        raise ValueError("dataset provenance points to a different array store")
    actual_manifest_hash = _sha256_file(dataset_dir / "array-manifest.json")
    if provenance.get("array_manifest_sha256") != actual_manifest_hash:
        raise ValueError("dataset array manifest does not match its provenance")
    if tuple(provenance.get("symbols", ())) != store.symbols:
        raise ValueError("dataset symbol schema does not match its provenance")
    if tuple(provenance.get("feature_columns", ())) != store.feature_names:
        raise ValueError("dataset feature schema does not match its provenance")
    target_schema = _mapping(provenance.get("target_schema", {}), "target schema")
    terminal_schema = _mapping(target_schema.get("terminal_net_bps", {}), "terminal target schema")
    if terminal_schema.get("shape") != list(store.targets["terminal_net_bps"].shape):
        raise ValueError("terminal target shape does not match provenance")
    return provenance


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            return "Infinity" if number > 0.0 else "-Infinity" if number < 0.0 else None
        return number
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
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
    fieldnames: list[str] = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _timestamp_iso(timestamp_ns: int) -> str:
    return str(np.datetime64(int(timestamp_ns), "ns")) + "Z"


def _range_payload(item: IndexRange, timestamps: np.ndarray) -> dict[str, object]:
    return {
        "start_index": item.start,
        "stop_index_exclusive": item.stop,
        "rows": item.rows,
        "start": _timestamp_iso(int(timestamps[item.start])),
        "end_inclusive": _timestamp_iso(int(timestamps[item.stop - 1])),
    }


def _model_config(candidate: Mapping[str, object], seed: int) -> OverWinerModelConfig:
    architecture = str(candidate.get("architecture", "gru"))
    if architecture not in (
        "gru",
        "lstm",
        "hybrid_parallel",
        "gru_lstm",
        "lstm_gru",
    ):
        raise ValueError(
            "candidate architecture must be gru, lstm, hybrid_parallel, gru_lstm, or lstm_gru"
        )
    return OverWinerModelConfig(
        architecture=cast(Architecture, architecture),
        pair_embedding_size=_int_value(
            candidate.get("pair_embedding_size", 8), "pair_embedding_size"
        ),
        hidden_size=_int_value(candidate.get("hidden_size", 48), "hidden_size"),
        recurrent_layers=_int_value(candidate.get("recurrent_layers", 1), "recurrent_layers"),
        head_size=_int_value(candidate.get("head_size", 64), "head_size"),
        dropout=_float_value(candidate.get("dropout", 0.1), "dropout"),
        seed=seed,
    )


def _training_config(
    raw: Mapping[str, object], candidate: Mapping[str, object], seed: int
) -> StatefulTrainingConfig:
    return StatefulTrainingConfig(
        chunk_length=_int_value(raw.get("chunk_length", 2048), "chunk_length"),
        learning_rate=_float_value(candidate.get("learning_rate", 0.001), "learning_rate"),
        weight_decay=_float_value(raw.get("weight_decay", 0.0001), "weight_decay"),
        gradient_clip=_float_value(raw.get("gradient_clip", 1.0), "gradient_clip"),
        seed=seed,
    )


def _loss_config(raw: Mapping[str, object]) -> OverWinerLossConfig:
    loss = _mapping(raw.get("loss", {}), "training.loss")
    return OverWinerLossConfig(
        mean_weight=float(loss.get("mean_weight", 0.35)),
        quantile_weight=float(loss.get("quantile_weight", 0.45)),
        positive_weight=float(loss.get("positive_weight", 0.10)),
        goal_weight=float(loss.get("goal_weight", 0.10)),
        target_clip_bps=float(loss.get("target_clip_bps", 500.0)),
    )


def _constraints(raw: Mapping[str, object]) -> SelectionConstraints:
    return SelectionConstraints(
        minimum_trades=_int_value(raw.get("minimum_trades", 30), "minimum_trades"),
        minimum_total_return_bps=_float_value(
            raw.get("minimum_total_return_bps", 0.0), "minimum_total_return_bps"
        ),
        maximum_drawdown_bps=_float_value(raw["maximum_drawdown_bps"], "maximum_drawdown_bps")
        if raw.get("maximum_drawdown_bps") is not None
        else None,
        maximum_brier_score=_float_value(raw["maximum_brier_score"], "maximum_brier_score")
        if raw.get("maximum_brier_score") is not None
        else None,
        maximum_calibration_error=_float_value(
            raw["maximum_calibration_error"], "maximum_calibration_error"
        )
        if raw.get("maximum_calibration_error") is not None
        else None,
        maximum_symbol_trade_share=_float_value(
            raw.get("maximum_symbol_trade_share", 1.0),
            "maximum_symbol_trade_share",
        ),
        maximum_month_trade_share=_float_value(
            raw.get("maximum_month_trade_share", 1.0), "maximum_month_trade_share"
        ),
        minimum_distinct_months=_int_value(
            raw.get("minimum_distinct_months", 1), "minimum_distinct_months"
        ),
    )


def _candidate_grid(raw: Mapping[str, object]) -> tuple[PolicyCandidate, ...]:
    return policy_candidate_grid(
        horizons_minutes=[int(value) for value in _sequence(raw["horizons_minutes"], "horizons")],
        mean_net_thresholds_bps=[
            float(value) for value in _sequence(raw["mean_net_thresholds_bps"], "mean thresholds")
        ],
        q10_net_thresholds_bps=[
            float(value) for value in _sequence(raw["q10_net_thresholds_bps"], "q10 thresholds")
        ],
        p_positive_thresholds=[
            float(value) for value in _sequence(raw["p_positive_thresholds"], "positive thresholds")
        ],
        p_net_ge_30_thresholds=[
            float(value) for value in _sequence(raw["p_net_ge_30_thresholds"], "goal thresholds")
        ],
    )


def _prediction_quality(
    outputs: Mapping[str, np.ndarray],
    targets: np.ndarray,
    label_mask: np.ndarray,
) -> dict[str, object]:
    realized = np.asarray(targets, dtype=np.float32)
    valid = np.broadcast_to(np.asarray(label_mask, dtype=bool)[..., None], realized.shape).copy()
    valid &= np.isfinite(realized)
    if not bool(valid.any()):
        raise ValueError("prediction quality interval contains no valid labels")
    predicted_mean = np.asarray(outputs["mean_net_bps"], dtype=np.float32)
    errors = predicted_mean[valid] - realized[valid]
    positive = binary_calibration_metrics(
        realized[valid] > 0.0,
        np.asarray(outputs["p_positive"], dtype=np.float32)[valid],
    )
    goal = binary_calibration_metrics(
        realized[valid] >= 30.0,
        np.asarray(outputs["p_net_ge_30"], dtype=np.float32)[valid],
    )
    return {
        "rows": int(valid.sum()),
        "mean_absolute_error_bps": float(np.mean(np.abs(errors))),
        "root_mean_squared_error_bps": float(np.sqrt(np.mean(np.square(errors)))),
        "mean_error_bps": float(np.mean(errors)),
        "positive_calibration": asdict(positive),
        "net_ge_30_calibration": asdict(goal),
        "quantile_coverage": quantile_coverage_metrics(
            np.asarray(outputs["net_quantiles_bps"]), realized, valid
        ),
    }


def _slice_outputs(
    outputs: Mapping[str, np.ndarray], start: int, stop: int
) -> dict[str, np.ndarray]:
    if start < 0 or stop <= start:
        raise ValueError("invalid prediction output slice")
    return {name: np.asarray(values[start:stop]) for name, values in outputs.items()}


def _ensemble_add(
    accumulator: dict[str, np.ndarray] | None,
    values: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    if accumulator is None:
        return {name: np.asarray(array, dtype=np.float32).copy() for name, array in values.items()}
    if set(accumulator) != set(values):
        raise ValueError("ensemble output keys changed between seeds")
    for name, array in values.items():
        incoming = np.asarray(array, dtype=np.float32)
        if incoming.shape != accumulator[name].shape:
            raise ValueError("ensemble output shape changed between seeds")
        accumulator[name] += incoming
    return accumulator


def _diagnostic_policy(selection: ValidationSelection) -> FrozenPolicy:
    available = [
        evaluation for evaluation in selection.evaluations if len(evaluation.result.trades) > 0
    ]
    if not available:
        return selection.policy
    best = max(
        available,
        key=lambda evaluation: (
            evaluation.result.total_log_return,
            -evaluation.result.maximum_drawdown_bps,
        ),
    )
    base = selection.policy
    return FrozenPolicy(
        enabled=True,
        candidate=best.candidate,
        selected_on_model_id=base.selected_on_model_id,
        validation_start_ns=base.validation_start_ns,
        validation_end_ns=base.validation_end_ns,
        candidate_count=len(selection.evaluations),
        reason="diagnostic-only validation winner; never grants operational authority",
    )


def _evaluation_for_candidate(
    selection: ValidationSelection, candidate: PolicyCandidate | None
) -> CandidateEvaluation | None:
    if candidate is None:
        return None
    return next(
        (evaluation for evaluation in selection.evaluations if evaluation.candidate == candidate),
        None,
    )


def _frontier_rows(
    selection: ValidationSelection, required_stress_bps: float
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for evaluation in selection.evaluations:
        candidate = evaluation.candidate
        result = evaluation.result
        stress = fee_stress_metrics(result, required_stress_bps)
        rows.append(
            {
                **asdict(candidate),
                "accepted_before_fee_stress": evaluation.accepted,
                "rejection_reasons": "|".join(evaluation.rejection_reasons),
                "trades": len(result.trades),
                "sum_net_bps": result.sum_net_bps,
                "total_log_return": result.total_log_return,
                "compounded_return_bps": result.total_return_bps,
                "win_rate": result.win_rate,
                "maximum_drawdown_bps": result.maximum_drawdown_bps,
                "maximum_symbol_trade_share": result.maximum_symbol_trade_share,
                "positive_brier": result.positive_calibration.brier_score,
                "positive_ece": result.positive_calibration.expected_calibration_error,
                "stress_bps": required_stress_bps,
                "stressed_sum_net_bps": stress["sum_net_bps"],
                "stressed_log_return": stress["total_log_return"],
                "stress_robust": bool(
                    evaluation.accepted and float(stress["total_log_return"]) > 0.0
                ),
            }
        )
    return rows


def _trade_rows(result: BacktestResult) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for trade in result.trades:
        row = asdict(trade)
        row["signal_time"] = _timestamp_iso(trade.signal_time_ns)
        row["entry_time"] = _timestamp_iso(trade.entry_time_ns)
        row["exit_time"] = _timestamp_iso(trade.exit_time_ns)
        rows.append(row)
    return rows


def _save_prediction_artifact(
    path: Path,
    timestamps: np.ndarray,
    outputs: Mapping[str, np.ndarray],
) -> None:
    with path.open("wb") as handle:
        np.savez(
            handle,
            timestamps_ns=np.asarray(timestamps, dtype=np.int64),
            mean_net_bps=np.asarray(outputs["mean_net_bps"], dtype=np.float32),
            net_quantiles_bps=np.asarray(outputs["net_quantiles_bps"], dtype=np.float32),
            p_positive=np.asarray(outputs["p_positive"], dtype=np.float32),
            p_net_ge_30=np.asarray(outputs["p_net_ge_30"], dtype=np.float32),
        )


def main() -> int:
    args = _parser().parse_args()
    monotonic_started = time.monotonic()
    started = datetime.now(UTC)
    config = _load_config(args.config)
    if config.get("mode") != "research_only_no_orders":
        raise ValueError("OverWiner campaign must remain research_only_no_orders")
    safety = _mapping(config.get("safety", {}), "safety")
    if safety.get("no_mainnet_order_path") is not True:
        raise ValueError("training configuration must explicitly forbid mainnet orders")

    dataset_dir = args.dataset_dir or Path(str(config["dataset_dir"]))
    configured_root = Path(str(config["results_dir"]))
    run_name = started.strftime("%Y%m%dT%H%M%SZ") + (
        "-selection-only" if args.selection_only else "-locked-test"
    )
    output = args.out or configured_root / run_name
    output.mkdir(parents=True, exist_ok=False)
    checkpoints_dir = output / "checkpoints"
    checkpoints_dir.mkdir()

    training_raw = _mapping(config["training"], "training")
    search_raw = _mapping(config["search"], "search")
    split_raw = _mapping(config["splits"], "splits")
    final_raw = _mapping(config["final_fit"], "final_fit")
    policy_raw = _mapping(config["policy_grid"], "policy_grid")
    reporting_raw = _mapping(config["reporting"], "reporting")
    device_name = str(training_raw.get("device", "cpu"))
    if device_name != "cpu":
        raise ValueError("this reproducible campaign currently requires the declared CPU device")
    threads = args.torch_threads or int(training_raw.get("torch_threads", 8))
    if threads < 1:
        raise ValueError("torch thread count must be positive")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(max(1, min(4, threads)))
    device = torch.device("cpu")

    store = OverWinerArrayStore.open(dataset_dir)
    required_targets = {"terminal_net_bps", "label_mask"}
    if not required_targets.issubset(store.targets):
        raise ValueError("dataset is missing fixed-horizon targets or label mask")
    terminal = store.targets["terminal_net_bps"]
    label_mask = store.targets["label_mask"]
    if terminal.shape != (store.time_rows, 10, len(EXIT_HORIZONS_MINUTES)):
        raise ValueError("terminal_net_bps does not match [time, 10, 4]")
    provenance_path = Path(str(config["dataset_provenance_manifest"]))
    provenance = _verify_dataset_provenance(provenance_path, dataset_dir=dataset_dir, store=store)

    splits = make_campaign_splits(
        store.timestamps,
        label_mask,
        inner_validation_start=str(split_raw["inner_validation_start"]),
        policy_validation_start=str(split_raw["policy_validation_start"]),
        test_start=str(split_raw["test_start"]),
        test_end=str(split_raw["test_end_exclusive"]),
        purge_minutes=int(split_raw.get("purge_minutes", 60)),
    )
    split_payload = {
        "inner_train": _range_payload(splits.inner_train, store.timestamps),
        "inner_validation": _range_payload(splits.inner_validation, store.timestamps),
        "final_train": _range_payload(splits.final_train, store.timestamps),
        "policy_validation": _range_payload(splits.policy_validation, store.timestamps),
        "locked_test": _range_payload(splits.locked_test, store.timestamps),
        "purge_minutes": splits.purge_minutes,
    }
    _write_json(output / "resolved-config.json", config)
    _write_json(output / "splits.json", split_payload)

    dataset_files = {
        "array_manifest": dataset_dir / "array-manifest.json",
        "features": dataset_dir / "features.npy",
        "timestamps": dataset_dir / "timestamps.npy",
        "availability": dataset_dir / "availability.npy",
        "terminal_net_bps": dataset_dir / "targets/terminal_net_bps.npy",
        "label_mask": dataset_dir / "targets/label_mask.npy",
        "provenance_manifest": provenance_path,
    }
    dataset_hashes = {name: _sha256_file(path) for name, path in dataset_files.items()}
    _write_json(output / "dataset-hashes.json", dataset_hashes)

    print(
        f"campaign={config.get('campaign_id')} rows={store.time_rows:,} "
        f"features={store.feature_count} device=cpu threads={threads}",
        flush=True,
    )
    print("fitting inner train-only robust scaler", flush=True)
    inner_scaler = TrainOnlyRobustScaler.fit(
        store.features,
        np.arange(splits.inner_train.start, splits.inner_train.stop, dtype=np.int64),
        availability=store.availability,
    )

    raw_candidates = [
        _mapping(value, "search candidate")
        for value in _sequence(search_raw["candidates"], "search.candidates")
    ]
    max_trials = args.max_trials or int(search_raw.get("maximum_trials", 8))
    min_trials = min(int(search_raw.get("minimum_trials", 4)), max_trials)
    campaign_patience = int(search_raw.get("campaign_patience", 3))
    max_epochs = args.max_epochs or int(training_raw.get("maximum_epochs", 3))
    epoch_patience = int(training_raw.get("epoch_patience", 1))
    minimum_delta = float(training_raw.get("minimum_delta", 0.0001))
    if not 1 <= max_trials <= len(raw_candidates):
        raise ValueError("maximum trial count is outside the declared candidate list")
    if max_epochs < 1 or epoch_patience < 1 or campaign_patience < 1:
        raise ValueError("epoch and campaign limits must be positive")
    loss_config = _loss_config(training_raw)

    trial_rows: list[dict[str, object]] = []
    epoch_rows: list[dict[str, object]] = []
    global_best_loss = float("inf")
    best_trial_index: int | None = None
    best_epoch = 0
    best_candidate: dict[str, Any] | None = None
    campaign_without_improvement = 0
    campaign_stop_reason = "maximum_trials_reached"

    for trial_index, candidate in enumerate(raw_candidates[:max_trials], start=1):
        trial_started = time.monotonic()
        trial_seed = 20260702
        seed_everything(trial_seed)
        model_config = _model_config(candidate, trial_seed)
        train_config = _training_config(training_raw, candidate, trial_seed)
        model = OverWinerSequenceModel(model_config).to(device)
        optimizer = build_optimizer(model, train_config)
        trial_best_loss = float("inf")
        trial_best_epoch = 0
        epochs_without_improvement = 0
        status = "completed"
        error_type = ""
        try:
            for epoch in range(1, max_epochs + 1):
                epoch_started = time.monotonic()
                train_metrics = train_stateful_epoch(
                    model,
                    optimizer,
                    features=store.features,
                    availability=store.availability,
                    terminal_net_bps=terminal,
                    label_mask=label_mask,
                    scaler=inner_scaler,
                    start=splits.inner_train.start,
                    stop=splits.inner_train.stop,
                    training_config=train_config,
                    loss_config=loss_config,
                    device=device,
                )
                validation_metrics = evaluate_stateful_loss(
                    model,
                    features=store.features,
                    availability=store.availability,
                    terminal_net_bps=terminal,
                    label_mask=label_mask,
                    scaler=inner_scaler,
                    context_start=0,
                    evaluation_start=splits.inner_validation.start,
                    evaluation_stop=splits.inner_validation.stop,
                    chunk_length=train_config.chunk_length,
                    loss_config=loss_config,
                    device=device,
                )
                epoch_rows.append(
                    {
                        "trial": trial_index,
                        "epoch": epoch,
                        "architecture": model_config.architecture,
                        "train_total": train_metrics.total,
                        "validation_total": validation_metrics.total,
                        "validation_mean": validation_metrics.mean,
                        "validation_quantile": validation_metrics.quantile,
                        "validation_positive_bce": validation_metrics.positive_bce,
                        "validation_goal30_conditional_bce": validation_metrics.goal30_bce,
                        "elapsed_seconds": time.monotonic() - epoch_started,
                    }
                )
                _write_csv(output / "epoch-history.csv", epoch_rows)
                print(
                    f"trial={trial_index}/{max_trials} epoch={epoch}/{max_epochs} "
                    f"train={train_metrics.total:.6f} val={validation_metrics.total:.6f}",
                    flush=True,
                )
                if validation_metrics.total < trial_best_loss - minimum_delta:
                    trial_best_loss = validation_metrics.total
                    trial_best_epoch = epoch
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= epoch_patience:
                        break
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            status = "failed_closed"
            error_type = type(exc).__name__
            print(f"trial={trial_index} failed_closed={error_type}", flush=True)

        improved_campaign = (
            status == "completed"
            and trial_best_epoch > 0
            and trial_best_loss < global_best_loss - minimum_delta
        )
        if improved_campaign:
            global_best_loss = trial_best_loss
            best_trial_index = trial_index
            best_epoch = trial_best_epoch
            best_candidate = dict(candidate)
            campaign_without_improvement = 0
        else:
            campaign_without_improvement += 1
        trial_rows.append(
            {
                "trial": trial_index,
                "status": status,
                "error_type": error_type,
                "candidate": json.dumps(candidate, sort_keys=True),
                "best_epoch": trial_best_epoch,
                "best_inner_validation_loss": trial_best_loss,
                "global_best_after_trial": global_best_loss,
                "campaign_improved": improved_campaign,
                "elapsed_seconds": time.monotonic() - trial_started,
            }
        )
        _write_csv(output / "trials.csv", trial_rows)
        del optimizer, model
        gc.collect()
        if trial_index >= min_trials and campaign_without_improvement >= campaign_patience:
            campaign_stop_reason = "campaign_patience_exhausted"
            break

    if best_candidate is None or best_trial_index is None or best_epoch < 1:
        raise RuntimeError("all declared model trials failed closed")
    print(
        f"selected trial={best_trial_index} epoch={best_epoch} "
        f"inner_validation_loss={global_best_loss:.6f}",
        flush=True,
    )

    print("fitting final April-December train-only scaler", flush=True)
    final_scaler = TrainOnlyRobustScaler.fit(
        store.features,
        np.arange(splits.final_train.start, splits.final_train.stop, dtype=np.int64),
        availability=store.availability,
    )
    declared_seeds = [int(value) for value in _sequence(final_raw["seeds"], "final seeds")]
    final_seed_count = args.final_seeds or len(declared_seeds)
    if not 1 <= final_seed_count <= len(declared_seeds):
        raise ValueError("final seed count is outside the declared seed list")
    seeds = declared_seeds[:final_seed_count]
    prediction_stop = (
        splits.policy_validation.stop if args.selection_only else splits.locked_test.stop
    )
    accumulator: dict[str, np.ndarray] | None = None
    checkpoint_paths: list[Path] = []
    final_epoch_rows: list[dict[str, object]] = []
    state_cursor = int(store.timestamps[-1])

    for seed_index, seed in enumerate(seeds, start=1):
        seed_everything(seed)
        model_config = _model_config(best_candidate, seed)
        train_config = _training_config(training_raw, best_candidate, seed)
        model = OverWinerSequenceModel(model_config).to(device)
        optimizer = build_optimizer(model, train_config)
        for epoch in range(1, best_epoch + 1):
            metrics = train_stateful_epoch(
                model,
                optimizer,
                features=store.features,
                availability=store.availability,
                terminal_net_bps=terminal,
                label_mask=label_mask,
                scaler=final_scaler,
                start=splits.final_train.start,
                stop=splits.final_train.stop,
                training_config=train_config,
                loss_config=loss_config,
                device=device,
            )
            final_epoch_rows.append(
                {
                    "seed": seed,
                    "epoch": epoch,
                    "train_total": metrics.total,
                    "train_mean": metrics.mean,
                    "train_quantile": metrics.quantile,
                    "train_positive_bce": metrics.positive_bce,
                    "train_goal30_conditional_bce": metrics.goal30_bce,
                }
            )
            _write_csv(output / "final-fit-history.csv", final_epoch_rows)
            print(
                f"final seed={seed_index}/{len(seeds)} epoch={epoch}/{best_epoch} "
                f"train={metrics.total:.6f}",
                flush=True,
            )

        predictions = predict_statefully(
            model,
            features=store.features,
            availability=store.availability,
            scaler=final_scaler,
            context_start=0,
            prediction_start=splits.prediction.start,
            prediction_stop=prediction_stop,
            chunk_length=train_config.chunk_length,
            device=device,
        )
        accumulator = _ensemble_add(accumulator, predictions)
        del predictions

        persisted_state = None
        if not args.selection_only:
            persisted_state = recurrent_state_to_cpu(
                replay_state(
                    model,
                    features=store.features,
                    availability=store.availability,
                    scaler=final_scaler,
                    start=0,
                    stop=store.time_rows,
                    chunk_length=train_config.chunk_length,
                    device=device,
                )
            )
        checkpoint_path = checkpoints_dir / f"seed-{seed}.pt"
        torch.save(
            {
                "model_state_dict": state_dict_to_cpu(model),
                "recurrent_state_after_dataset": persisted_state,
                "state_after_timestamp_ns": state_cursor if persisted_state is not None else None,
                "scaler_median": torch.from_numpy(final_scaler.median.copy()),
                "scaler_scale": torch.from_numpy(final_scaler.scale.copy()),
                "scaler_clip": final_scaler.clip,
                "model_config": model.metadata(),
                "training_seed": seed,
                "training_epochs": best_epoch,
                "research_only": True,
                "trade_authorized": False,
            },
            checkpoint_path,
        )
        checkpoint_paths.append(checkpoint_path)
        del optimizer, model, persisted_state
        gc.collect()

    if accumulator is None:
        raise RuntimeError("final ensemble produced no predictions")
    for values in accumulator.values():
        values /= float(len(seeds))

    checkpoint_hashes = {path.name: _sha256_file(path) for path in checkpoint_paths}
    model_identity = {
        "campaign_id": config.get("campaign_id"),
        "best_candidate": best_candidate,
        "best_epoch": best_epoch,
        "seeds": seeds,
        "checkpoint_hashes": checkpoint_hashes,
        "dataset_hashes": dataset_hashes,
        "feature_schema_sha256": canonical_schema_sha256(store.feature_names),
        "symbol_schema_sha256": canonical_schema_sha256(store.symbols),
        "dataset_provenance_sha256": dataset_hashes["provenance_manifest"],
    }
    model_id = "overwiner-" + _json_hash(model_identity)[:20]

    validation_offset_start = splits.policy_validation.start - splits.prediction.start
    validation_offset_stop = splits.policy_validation.stop - splits.prediction.start
    validation_outputs = _slice_outputs(
        accumulator, validation_offset_start, validation_offset_stop
    )
    validation_slice = splits.policy_validation.slice()
    validation_frame = prediction_frame_from_outputs(
        timestamps=store.timestamps[validation_slice],
        symbols=store.symbols,
        availability=store.availability[validation_slice],
        outputs=validation_outputs,
        split="validation",
        model_id=model_id,
    )
    grid = _candidate_grid(policy_raw)
    constraints_raw = _mapping(policy_raw.get("constraints", {}), "policy constraints")
    selection = select_policy_on_validation(
        validation_frame,
        terminal[validation_slice],
        grid,
        constraints=_constraints(constraints_raw),
    )
    required_stress = float(policy_raw.get("required_fee_stress_bps", 5.0))
    frozen_policy = freeze_stress_robust_policy(selection, extra_round_trip_bps=required_stress)
    diagnostic_policy = _diagnostic_policy(selection)
    frontier = _frontier_rows(selection, required_stress)
    _write_csv(output / "calibration-frontier.csv", frontier)

    operational_calibration_evaluation = _evaluation_for_candidate(
        selection, frozen_policy.candidate
    )
    diagnostic_calibration_evaluation = _evaluation_for_candidate(
        selection, diagnostic_policy.candidate
    )
    validation_quality = _prediction_quality(
        validation_outputs,
        terminal[validation_slice],
        label_mask[validation_slice],
    )

    reporting_stress = [
        float(value)
        for value in _sequence(reporting_raw.get("fee_stress_bps", [0, 1, 2, 5]), "fee stress")
    ]
    test_result: BacktestResult | None = None
    diagnostic_test_result: BacktestResult | None = None
    test_quality: dict[str, object] | None = None
    test_outputs: dict[str, np.ndarray] | None = None
    if not args.selection_only:
        test_offset_start = splits.locked_test.start - splits.prediction.start
        test_offset_stop = splits.locked_test.stop - splits.prediction.start
        test_outputs = _slice_outputs(accumulator, test_offset_start, test_offset_stop)
        test_slice = splits.locked_test.slice()
        test_frame = prediction_frame_from_outputs(
            timestamps=store.timestamps[test_slice],
            symbols=store.symbols,
            availability=store.availability[test_slice],
            outputs=test_outputs,
            split="test",
            model_id=model_id,
        )
        # This is the first and only locked-target access after model and policy freeze.
        test_result = backtest_fixed_horizon(test_frame, terminal[test_slice], frozen_policy)
        diagnostic_test_result = backtest_fixed_horizon(
            test_frame, terminal[test_slice], diagnostic_policy
        )
        test_quality = _prediction_quality(
            test_outputs, terminal[test_slice], label_mask[test_slice]
        )
        print(
            f"locked_test status={test_result.status} trades={len(test_result.trades)} "
            f"sum_net_bps={test_result.sum_net_bps:.2f}",
            flush=True,
        )

    realtime_history_length = int(final_raw.get("realtime_history_length", 4320))
    input_contract = {
        "symbols": list(store.symbols),
        "feature_names": list(store.feature_names),
        "symbol_schema_sha256": canonical_schema_sha256(store.symbols),
        "feature_schema_sha256": canonical_schema_sha256(store.feature_names),
        "history_length": realtime_history_length,
        "state_after_timestamp_ns": state_cursor if not args.selection_only else None,
        "state_contract": (
            "load recurrent_state_after_dataset from every seed checkpoint, then consume "
            "each contiguous stateful row exactly once"
        ),
    }
    metadata = {
        "model_id": model_id,
        "model_family": "overwiner_shared_pair_causal_sequence_ensemble",
        "research_only": True,
        "paper_only": True,
        "trade_authorized": False,
        "deployment_ready": False,
        "operational_default": "NO_TRADE",
        "best_candidate": best_candidate,
        "selected_epoch": best_epoch,
        "seeds": seeds,
        "checkpoint_hashes": checkpoint_hashes,
        "input_contract": input_contract,
        "history_length": realtime_history_length,
        "training_targets_used": ["terminal_net_bps", "label_mask"],
        "forbidden_oracle_targets": [
            "winner_symbol_id",
            "best_close_exit_minute",
            "best_close_net_bps",
            "oracle_action_pair",
            "oracle_action_holding_minutes",
        ],
        "exit_horizons_minutes": list(EXIT_HORIZONS_MINUTES),
        "round_trip_cost_bps_already_in_targets": 21.0,
        "spread_bps_modeled": 0.0,
        "slippage_bps_modeled": 0.0,
        "dataset_provenance": {
            "path": str(provenance_path),
            "sha256": dataset_hashes["provenance_manifest"],
            "round_trip_cost_bps": _mapping(provenance.get("config", {}), "provenance config")[
                "round_trip_cost_bps"
            ],
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "scaler": final_scaler.to_dict(),
        "frozen_policy": asdict(frozen_policy),
    }
    _write_json(output / "model-metadata.json", metadata)

    if bool(reporting_raw.get("save_predictions", True)):
        _save_prediction_artifact(
            output / "predictions-validation.npz",
            store.timestamps[validation_slice],
            validation_outputs,
        )
        if test_outputs is not None:
            _save_prediction_artifact(
                output / "predictions-locked-test.npz",
                store.timestamps[splits.locked_test.slice()],
                test_outputs,
            )

    if operational_calibration_evaluation is not None:
        _write_csv(
            output / "trades-validation-operational.csv",
            _trade_rows(operational_calibration_evaluation.result),
        )
    if diagnostic_calibration_evaluation is not None:
        _write_csv(
            output / "trades-validation-diagnostic.csv",
            _trade_rows(diagnostic_calibration_evaluation.result),
        )
    if test_result is not None:
        _write_csv(output / "trades-locked-test-operational.csv", _trade_rows(test_result))
    if diagnostic_test_result is not None:
        _write_csv(
            output / "trades-locked-test-diagnostic.csv",
            _trade_rows(diagnostic_test_result),
        )

    operational_validation = (
        backtest_result_payload(operational_calibration_evaluation.result)
        if operational_calibration_evaluation is not None
        else None
    )
    diagnostic_validation = (
        backtest_result_payload(diagnostic_calibration_evaluation.result)
        if diagnostic_calibration_evaluation is not None
        else None
    )
    summary: dict[str, object] = {
        "campaign_id": config.get("campaign_id"),
        "model_id": model_id,
        "status": "selection_only" if args.selection_only else "locked_test_completed",
        "research_only": True,
        "trade_authorized": False,
        "deployment_ready": False,
        "operational_action": "NO_TRADE",
        "dataset_period": {
            "start": _timestamp_iso(int(store.timestamps[0])),
            "end": _timestamp_iso(int(store.timestamps[-1])),
            "rows": store.time_rows,
        },
        "round_trip_cost_bps": 21.0,
        "spread_bps_modeled": 0.0,
        "slippage_bps_modeled": 0.0,
        "dataset_provenance_sha256": dataset_hashes["provenance_manifest"],
        "splits": split_payload,
        "search": {
            "trials_completed": len(trial_rows),
            "maximum_trials": max_trials,
            "maximum_epochs": max_epochs,
            "stop_reason": campaign_stop_reason,
            "selected_trial": best_trial_index,
            "selected_epoch": best_epoch,
            "selected_inner_validation_loss": global_best_loss,
            "selected_candidate": best_candidate,
        },
        "ensemble_seeds": seeds,
        "validation_prediction_quality": validation_quality,
        "frozen_operational_policy": asdict(frozen_policy),
        "diagnostic_policy": asdict(diagnostic_policy),
        "validation_operational": operational_validation,
        "validation_diagnostic": diagnostic_validation,
        "validation_operational_fee_stress": (
            [
                fee_stress_metrics(operational_calibration_evaluation.result, stress)
                for stress in reporting_stress
            ]
            if operational_calibration_evaluation is not None
            else []
        ),
        "locked_test_prediction_quality": test_quality,
        "locked_test_operational": (
            backtest_result_payload(test_result) if test_result is not None else None
        ),
        "locked_test_operational_fee_stress": (
            [fee_stress_metrics(test_result, stress) for stress in reporting_stress]
            if test_result is not None
            else []
        ),
        "locked_test_diagnostic": (
            backtest_result_payload(diagnostic_test_result)
            if diagnostic_test_result is not None
            else None
        ),
        "locked_test_diagnostic_fee_stress": (
            [fee_stress_metrics(diagnostic_test_result, stress) for stress in reporting_stress]
            if diagnostic_test_result is not None
            else []
        ),
        "artifacts": {
            "output_directory": str(output),
            "model_metadata": "model-metadata.json",
            "checkpoint_hashes": checkpoint_hashes,
        },
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.monotonic() - monotonic_started,
        "important_limitations": [
            (
                "The phase-one perfect result is a future-aware oracle ceiling, "
                "not learnable evidence."
            ),
            (
                "This model uses fixed exits; EXIT_NOW/optimal stopping requires "
                "open-position path state."
            ),
            "The locked test cannot be used to repair this model or threshold policy.",
            (
                "No model output creates live or paper order authority; "
                "operational default is NO_TRADE."
            ),
        ],
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("OverWiner campaign interrupted; partial ledgers remain for audit.", file=sys.stderr)
        raise SystemExit(130) from None

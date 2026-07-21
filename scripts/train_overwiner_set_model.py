#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml

from quantbot.ml.overwiner import (
    PAIR_COUNT,
    OverWinerArrayStore,
    TrainOnlyRobustScaler,
    fit_train_only_robust_scaler,
)
from quantbot.ml.overwiner_model import (
    OverWinerLossConfig,
    OverWinerModelConfig,
    OverWinerSequenceModel,
)
from quantbot.ml.overwiner_set_campaign import (
    ExpansionGateDecision,
    IndexRange,
    PairedDayBootstrap,
    SetPredictionEvaluation,
    dataclass_payload,
    ensemble_factorized_probabilities,
    evaluate_expansion_gate,
    evaluate_set_predictions,
    make_set_campaign_splits,
    paired_utc_day_bootstrap,
    sha256_file,
    validate_compact_targets,
    verify_declared_file_hashes,
)
from quantbot.ml.overwiner_set_target_store import (
    UNIQUE_ACTION_COUNT,
    OverWinerSetTargetStore,
)
from quantbot.ml.overwiner_timing import (
    OverWinerTimingHead,
    PairConstantTimingBaseline,
    TimingHurdleOutputs,
    factorized_timing_set_loss,
    timing_hurdle_probabilities,
)
from quantbot.ml.overwiner_training import (
    StatefulTrainingConfig,
    build_optimizer,
    evaluate_stateful_loss,
    seed_everything,
    state_dict_to_cpu,
    train_stateful_epoch,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the research-only OverWiner set-valued timing hurdle. "
            "This command cannot create or submit exchange orders."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/overwiner-set-model.research.yaml"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-encoder-epochs", type=int)
    parser.add_argument("--max-head-epochs", type=int)
    parser.add_argument("--final-checkpoint-count", type=int)
    parser.add_argument(
        "--max-rows-per-stage",
        type=int,
        help="Smoke-only cap: tail of each train range and head of each score range.",
    )
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="Stop after the December comparison even when its gate passes.",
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
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = _mapping(loaded, "configuration")
    if config.get("mode") != "research_only_no_orders":
        raise ValueError("set-model campaign must use research_only_no_orders mode")
    safety = _mapping(config.get("safety"), "safety")
    required = {
        "research_only": True,
        "deployment_ready": False,
        "trade_authorized": False,
        "default_action": "NO_TRADE",
        "no_mainnet_order_path": True,
    }
    for key, expected in required.items():
        if safety.get(key) != expected:
            raise ValueError(f"unsafe set-model configuration: {key} must be {expected!r}")
    return config


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(dataclass_payload(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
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


def _raw_array_sha256(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    array = np.asarray(values)
    for start in range(0, len(array), 65_536):
        digest.update(np.ascontiguousarray(array[start : start + 65_536]).tobytes())
    return digest.hexdigest()


def _verify_store_alignment(
    base: OverWinerArrayStore,
    set_store: OverWinerSetTargetStore,
) -> dict[str, object]:
    if set_store.time_rows != len(base.timestamps):
        raise ValueError("base and compact set-target stores have different row counts")
    if set_store.symbols != base.symbols:
        raise ValueError("base and compact set-target stores have different symbol order")
    validate_compact_targets(
        set_store.acceptable_action_indices,
        set_store.target_valid,
        action_count=UNIQUE_ACTION_COUNT,
    )
    timestamp_manifest = _mapping(set_store.manifest.get("timestamps"), "timestamps")
    timestamp_hash = _raw_array_sha256(base.timestamps)
    if timestamp_manifest.get("sha256_raw_int64") != timestamp_hash:
        raise ValueError("compact store timestamp hash does not match the base store")
    set_provenance = _mapping(set_store.manifest.get("provenance"), "set provenance")
    actual_base_manifest_hash = sha256_file(base.root / "array-manifest.json")
    actual_base_timestamps_hash = sha256_file(base.root / "timestamps.npy")
    if set_provenance.get("base_array_manifest_sha256") != actual_base_manifest_hash:
        raise ValueError("set store provenance does not match the base array manifest")
    if set_provenance.get("base_timestamps_npy_sha256") != actual_base_timestamps_hash:
        raise ValueError("set store provenance does not match the base timestamp artifact")
    surface = _mapping(set_store.manifest.get("surface_schema"), "surface_schema")
    if int(surface.get("maximum_lookahead_minutes", -1)) != 68:
        raise ValueError("compact target store must declare exactly 68 minutes lookahead")
    if float(surface.get("base_round_trip_cost_bps", -1.0)) != 21.0:
        raise ValueError("compact targets must include exactly 21 bps round-trip cost")
    point_config = _mapping(set_store.manifest.get("point_config"), "point_config")
    if (
        float(point_config.get("minimum_net_bps", -1.0)) != 30.0
        or float(point_config.get("maximum_regret_bps", -1.0)) != 20.0
        or int(point_config.get("point_capacity", -1)) != 6
    ):
        raise ValueError("compact store does not use the frozen 30/20-bps six-point contract")
    arrays = _mapping(set_store.manifest.get("arrays"), "set-target arrays")
    declared: dict[str, str] = {}
    for name in (
        "acceptable_action_indices",
        "target_valid",
        "open_prices",
        "close_prices",
    ):
        metadata = _mapping(arrays.get(name), f"array {name}")
        declared[str(metadata.get("path"))] = str(metadata.get("sha256"))
    verified = verify_declared_file_hashes(
        set_store.root,
        declared,
        required_paths=(
            "acceptable_action_indices.npy",
            "target_valid.npy",
            "open_prices.npy",
            "close_prices.npy",
        ),
    )
    return {
        "base_array_manifest_sha256": actual_base_manifest_hash,
        "base_features_sha256": sha256_file(base.root / "features.npy"),
        "base_timestamps_sha256": actual_base_timestamps_hash,
        "base_terminal_targets_sha256": sha256_file(
            base.root / "targets/terminal_net_bps.npy"
        ),
        "base_label_mask_sha256": sha256_file(base.root / "targets/label_mask.npy"),
        "compact_manifest_sha256": sha256_file(set_store.root / "manifest.json"),
        "compact_timestamp_raw_sha256": timestamp_hash,
        "compact_array_hashes": verified,
    }


def _verify_base_provenance(base: OverWinerArrayStore, path: Path) -> dict[str, object]:
    provenance = _mapping(
        json.loads(path.read_text(encoding="utf-8")), "dataset provenance"
    )
    actual_manifest_hash = sha256_file(base.root / "array-manifest.json")
    if provenance.get("array_manifest_sha256") != actual_manifest_hash:
        raise ValueError("base array manifest does not match dataset provenance")
    provenance_config = _mapping(provenance.get("config"), "provenance config")
    if float(provenance_config.get("round_trip_cost_bps", -1.0)) != 21.0:
        raise ValueError("base fixed-return targets must include exactly 21 bps")
    if int(provenance_config.get("maximum_holding_minutes", -1)) != 60:
        raise ValueError("base fixed-return target horizon must be 60 minutes")
    if provenance.get("paper_research_only") is not True:
        raise ValueError("base dataset provenance must declare paper research only")
    return {
        "provenance_manifest": str(path),
        "provenance_manifest_sha256": sha256_file(path),
        "array_manifest_sha256": actual_manifest_hash,
    }


def _stage_range(item: IndexRange, cap: int | None, *, training: bool) -> IndexRange:
    if cap is None:
        return item
    if cap < 1:
        raise ValueError("max-rows-per-stage must be positive")
    if item.rows <= cap:
        return item
    if training:
        return IndexRange(item.stop - cap, item.stop)
    return IndexRange(item.start, item.start + cap)


def _normalized_tensor(
    base: OverWinerArrayStore,
    scaler: TrainOnlyRobustScaler,
    start: int,
    stop: int,
    device: torch.device,
) -> torch.Tensor:
    raw = np.asarray(base.features[start:stop], dtype=np.float32)
    available = np.asarray(base.availability[start:stop], dtype=bool)
    if bool(np.any(available[..., None] & ~np.isfinite(raw))):
        raise ValueError("available features must be finite")
    normalized = scaler.transform(raw, availability=available)
    return torch.from_numpy(normalized[None]).to(device)


def _target_tensors(
    base: OverWinerArrayStore,
    set_store: OverWinerSetTargetStore,
    start: int,
    stop: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.from_numpy(
        np.array(
            set_store.acceptable_action_indices[start:stop],
            dtype=np.uint8,
            copy=True,
        )[None]
    ).to(device)
    valid = np.asarray(set_store.target_valid[start:stop], dtype=bool) & np.asarray(
        base.availability[start:stop], dtype=bool
    )
    return indices, torch.from_numpy(valid[None]).to(device)


def _timing_outputs(
    head: torch.nn.Module,
    reference: torch.Tensor,
) -> TimingHurdleOutputs:
    raw = head(reference)
    if not isinstance(raw, Mapping):
        raise TypeError("timing head must return a mapping")
    return {
        "opportunity_logits": cast(torch.Tensor, raw["opportunity_logits"]),
        "conditional_action_logits": cast(
            torch.Tensor, raw["conditional_action_logits"]
        ),
    }


def _train_timing_epoch(
    encoder: OverWinerSequenceModel,
    head: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    feature_conditioned: bool,
    base: OverWinerArrayStore,
    set_store: OverWinerSetTargetStore,
    scaler: TrainOnlyRobustScaler,
    train_range: IndexRange,
    chunk_length: int,
    gradient_clip: float,
    device: torch.device,
) -> dict[str, float | int]:
    encoder.eval()
    head.train()
    state: Any = None
    weighted = {
        "total": 0.0,
        "occurrence_bce": 0.0,
        "conditional_set_nll": 0.0,
        "conditional_contribution": 0.0,
    }
    valid_rows = 0
    nonempty_rows = 0
    chunks = 0
    for start in range(train_range.start, train_range.stop, chunk_length):
        stop = min(start + chunk_length, train_range.stop)
        targets, valid = _target_tensors(base, set_store, start, stop, device)
        if feature_conditioned:
            x = _normalized_tensor(base, scaler, start, stop, device)
            with torch.no_grad():
                representation, state = encoder.pair_representation(x, state)
                state = encoder.detach_state(state)
            reference = representation.detach()
        else:
            reference = valid.to(torch.float32)
        if not bool(valid.any()):
            chunks += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        outputs = _timing_outputs(head, reference)
        loss, parts = factorized_timing_set_loss(outputs, targets, valid)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("timing loss became non-finite")
        loss.backward()  # type: ignore[no-untyped-call]
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), gradient_clip)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError("timing gradient became non-finite")
        optimizer.step()
        weight = int(parts["valid_rows"])
        for name in weighted:
            weighted[name] += float(parts[name]) * weight
        valid_rows += weight
        nonempty_rows += int(parts["nonempty_rows"])
        chunks += 1
    if valid_rows == 0:
        raise ValueError("timing training epoch contains no valid target rows")
    return {
        **{name: value / valid_rows for name, value in weighted.items()},
        "valid_rows": valid_rows,
        "nonempty_rows": nonempty_rows,
        "chunks": chunks,
    }


def _replay_representation_state(
    encoder: OverWinerSequenceModel,
    base: OverWinerArrayStore,
    scaler: TrainOnlyRobustScaler,
    *,
    start: int,
    stop: int,
    chunk_length: int,
    device: torch.device,
) -> Any:
    state: Any = None
    encoder.eval()
    with torch.no_grad():
        for chunk_start in range(start, stop, chunk_length):
            chunk_stop = min(chunk_start + chunk_length, stop)
            x = _normalized_tensor(base, scaler, chunk_start, chunk_stop, device)
            _, state = encoder.pair_representation(x, state)
            state = encoder.detach_state(state)
    return state


def _predict_timing(
    encoder: OverWinerSequenceModel,
    head: torch.nn.Module,
    *,
    feature_conditioned: bool,
    base: OverWinerArrayStore,
    scaler: TrainOnlyRobustScaler,
    context_start: int,
    score_range: IndexRange,
    chunk_length: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    encoder.eval()
    head.eval()
    state: Any = None
    if feature_conditioned:
        state = _replay_representation_state(
            encoder,
            base,
            scaler,
            start=context_start,
            stop=score_range.start,
            chunk_length=chunk_length,
            device=device,
        )
    occurrence_parts: list[np.ndarray] = []
    conditional_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(score_range.start, score_range.stop, chunk_length):
            stop = min(start + chunk_length, score_range.stop)
            if feature_conditioned:
                x = _normalized_tensor(base, scaler, start, stop, device)
                representation, state = encoder.pair_representation(x, state)
                state = encoder.detach_state(state)
                reference = representation
            else:
                reference = torch.zeros(
                    (1, stop - start, PAIR_COUNT), dtype=torch.float32, device=device
                )
            probabilities = timing_hurdle_probabilities(
                _timing_outputs(head, reference)
            )
            occurrence_parts.append(
                probabilities["p_opportunity"][0].cpu().numpy().astype(np.float32)
            )
            conditional_parts.append(
                probabilities["conditional_action_probability"][0]
                .cpu()
                .numpy()
                .astype(np.float32)
            )
    return np.concatenate(occurrence_parts), np.concatenate(conditional_parts)


def _evaluate_predictions(
    occurrence: np.ndarray,
    conditional: np.ndarray,
    base: OverWinerArrayStore,
    set_store: OverWinerSetTargetStore,
    score_range: IndexRange,
    calibration_bins: int,
) -> SetPredictionEvaluation:
    return evaluate_set_predictions(
        occurrence,
        conditional,
        np.asarray(set_store.acceptable_action_indices[score_range.slice()]),
        np.asarray(set_store.target_valid[score_range.slice()])
        & np.asarray(base.availability[score_range.slice()]),
        calibration_bins=calibration_bins,
    )


def _bootstrap_gate(
    timestamps: np.ndarray,
    score_range: IndexRange,
    candidate: SetPredictionEvaluation,
    baseline: SetPredictionEvaluation,
    target_valid: np.ndarray,
    gate_config: Mapping[str, Any],
    *,
    allow_insufficient_days: bool = False,
) -> ExpansionGateDecision:
    try:
        bootstrap = paired_utc_day_bootstrap(
            np.asarray(timestamps[score_range.slice()]),
            candidate.joint_nll_by_pair_row,
            baseline.joint_nll_by_pair_row,
            np.asarray(target_valid[score_range.slice()]),
            resamples=int(gate_config["bootstrap_resamples"]),
            confidence_level=float(gate_config["confidence_level"]),
            seed=int(gate_config["bootstrap_seed"]),
        )
    except ValueError as error:
        if not allow_insufficient_days or "at least two UTC days" not in str(error):
            raise
        maximum = float(np.finfo(np.float64).max)
        unavailable = PairedDayBootstrap(
            days=1,
            resamples=0,
            confidence_level=float(gate_config["confidence_level"]),
            observed_mean_delta=(
                candidate.metrics.joint_set_nll - baseline.metrics.joint_set_nll
            ),
            lower_delta=-maximum,
            upper_delta=maximum,
        )
        return ExpansionGateDecision(
            passed=False,
            reasons=("insufficient_utc_days_for_paired_bootstrap",),
            candidate=candidate.metrics,
            baseline=baseline.metrics,
            paired_day_bootstrap=unavailable,
        )
    return evaluate_expansion_gate(
        candidate,
        baseline,
        bootstrap,
        noninferiority_tolerance=float(gate_config["noninferiority_tolerance"]),
    )


def _save_compact_predictions(
    path: Path,
    timestamps: np.ndarray,
    occurrence: np.ndarray,
    conditional: np.ndarray,
) -> None:
    top_count = min(3, conditional.shape[-1])
    positions = np.argpartition(
        conditional, kth=conditional.shape[-1] - top_count, axis=-1
    )[..., -top_count:]
    probabilities = np.take_along_axis(conditional, positions, axis=-1)
    order = np.argsort(probabilities, axis=-1)[..., ::-1]
    positions = np.take_along_axis(positions, order, axis=-1)
    probabilities = np.take_along_axis(probabilities, order, axis=-1)
    best_position = np.argmax(conditional, axis=-1)
    # The hurdle decision is occurrence first, then an action conditional on
    # occurrence. Comparing one of 140 split action masses directly with the
    # complement would incorrectly require opportunity probabilities near one.
    map_action_id = np.where(occurrence > 0.5, best_position + 1, 0)
    np.savez_compressed(
        path,
        timestamps=np.asarray(timestamps, dtype=np.int64),
        p_opportunity=np.asarray(occurrence, dtype=np.float32),
        top3_action_ids=np.asarray(positions + 1, dtype=np.uint8),
        top3_conditional_probability=np.asarray(probabilities, dtype=np.float32),
        map_action_id=np.asarray(map_action_id, dtype=np.uint8),
    )


def _economic_map_diagnostics(
    occurrence: np.ndarray,
    conditional: np.ndarray,
    set_store: OverWinerSetTargetStore,
    score_range: IndexRange,
    extra_friction: Sequence[float],
) -> dict[str, object]:
    rows = np.arange(score_range.start, score_range.stop, dtype=np.int64)
    valid = np.asarray(set_store.target_valid[score_range.slice()], dtype=bool)
    best_position = np.argmax(conditional, axis=-1)
    selected = valid & (occurrence > 0.5)

    vocabulary = _mapping(set_store.manifest.get("vocabulary"), "vocabulary")
    actions = _sequence(vocabulary.get("actions"), "vocabulary actions")
    if len(actions) != UNIQUE_ACTION_COUNT:
        raise ValueError("compact store vocabulary does not contain 140 actions")
    points = [
        (
            int(_mapping(action, "action")["entry_delay_minutes"]),
            int(_mapping(action, "action")["actual_exit_offset_minutes"]),
        )
        for action in actions
    ]
    realized = np.full(selected.shape, np.nan, dtype=np.float64)
    best_cash = np.zeros(selected.shape, dtype=np.float64)
    for position, (delay, exit_offset) in enumerate(points):
        entry = rows + delay + 1
        exit_row = rows + exit_offset
        action_net = (
            np.asarray(set_store.close_prices[exit_row], dtype=np.float64)
            / np.asarray(set_store.open_prices[entry], dtype=np.float64)
            - 1.0
        ) * 10_000.0 - 21.0
        best_cash = np.maximum(best_cash, action_net)
        chosen = selected & (best_position == position)
        realized[chosen] = action_net[chosen]
    selected_net = realized[selected]
    selected_regret = (best_cash - realized)[selected]
    result: dict[str, object] = {
        "authority": "per_pair_diagnostic_no_cross_pair_portfolio",
        "selected_pair_rows": int(selected.sum()),
        "positive_selected_pair_rows": int(np.sum(selected_net > 0.0)),
        "sum_net_bps": float(selected_net.sum()) if len(selected_net) else 0.0,
        "mean_net_bps": float(selected_net.mean()) if len(selected_net) else None,
        "cash_aware_regret_mean_bps": (
            float(selected_regret.mean()) if len(selected_regret) else None
        ),
        "cash_aware_regret_q90_bps": (
            float(np.quantile(selected_regret, 0.90)) if len(selected_regret) else None
        ),
    }
    result["extra_friction_stress"] = [
        {
            "extra_friction_bps": float(stress),
            "sum_net_bps": (
                float(np.sum(selected_net - float(stress))) if len(selected_net) else 0.0
            ),
            "positive_fraction": (
                float(np.mean(selected_net - float(stress) > 0.0))
                if len(selected_net)
                else None
            ),
        }
        for stress in extra_friction
    ]
    return result


def _load_final_encoder(
    path: Path,
    device: torch.device,
) -> tuple[OverWinerSequenceModel, TrainOnlyRobustScaler, dict[str, object]]:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError("checkpoint payload must be a mapping")
    checkpoint = {str(key): value for key, value in raw.items()}
    if (
        checkpoint.get("research_only") is not True
        or checkpoint.get("trade_authorized") is not False
    ):
        raise ValueError("final encoder checkpoint lacks research-only safety declarations")
    if int(checkpoint.get("training_epochs", -1)) != 8:
        raise ValueError("final encoder checkpoint must contain the frozen eight-epoch recipe")
    metadata = _mapping(checkpoint.get("model_config"), "checkpoint model config")
    config = OverWinerModelConfig(**_mapping(metadata.get("config"), "model config values"))
    if config.architecture != "gru":
        raise ValueError("final timing stage accepts only the retained GRU checkpoints")
    model = OverWinerSequenceModel(config).to(device)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint model_state_dict is missing")
    model.load_state_dict(cast(Mapping[str, torch.Tensor], state), strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    scaler = TrainOnlyRobustScaler(
        median=np.asarray(cast(torch.Tensor, checkpoint["scaler_median"]).numpy()),
        scale=np.asarray(cast(torch.Tensor, checkpoint["scaler_scale"]).numpy()),
        clip=float(checkpoint["scaler_clip"]),
    )
    evidence = {
        "path": str(path),
        "sha256": sha256_file(path),
        "training_seed": int(checkpoint["training_seed"]),
        "training_epochs": int(checkpoint["training_epochs"]),
    }
    return model, scaler, evidence


def main() -> int:
    args = _parser().parse_args()
    config = _load_config(args.config)
    output_root = Path(str(config["results_dir"]))
    run_name = datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ")
    output = args.out or output_root / run_name
    output.mkdir(parents=True, exist_ok=False)
    checkpoints_dir = output / "checkpoints"
    checkpoints_dir.mkdir()
    _write_json(output / "resolved-config.json", config)

    training_raw = _mapping(config["training"], "training")
    torch.set_num_threads(int(training_raw["torch_threads"]))
    device = torch.device(str(training_raw["device"]))
    if device.type != "cpu":
        raise ValueError("the frozen set-model campaign is CPU-only")
    chunk_length = int(training_raw["chunk_length"])

    base = OverWinerArrayStore.open(str(config["base_dataset_dir"]))
    set_store = OverWinerSetTargetStore.open(
        str(config["set_target_store_dir"]), verify_hashes=True
    )
    required_targets = {"terminal_net_bps", "label_mask"}
    if not required_targets.issubset(base.targets):
        raise ValueError("base store lacks fixed-return training targets")
    hashes = _verify_store_alignment(base, set_store)
    hashes["base_provenance"] = _verify_base_provenance(
        base, Path(str(config["dataset_provenance_manifest"]))
    )
    _write_json(output / "dataset-hashes.json", hashes)

    split_raw = _mapping(config["splits"], "splits")
    splits = make_set_campaign_splits(
        np.asarray(base.timestamps),
        np.asarray(base.targets["label_mask"]),
        np.asarray(set_store.target_valid),
        np.asarray(base.availability),
        december_start=str(split_raw["december_start"]),
        january_start=str(split_raw["january_start"]),
        diagnostic_start=str(split_raw["consumed_diagnostic_start"]),
        diagnostic_end=str(split_raw["consumed_diagnostic_end_exclusive"]),
        purge_minutes=int(split_raw["purge_minutes"]),
    )
    _write_json(output / "splits.json", splits)
    train_cap = args.max_rows_per_stage
    inner_train = _stage_range(splits.inner_train, train_cap, training=True)
    december = _stage_range(splits.december_selection, train_cap, training=False)

    encoder_raw = _mapping(config["inner_encoder"], "inner_encoder")
    encoder_epochs = int(encoder_raw["fixed_epochs"])
    if args.max_encoder_epochs is not None:
        encoder_epochs = min(encoder_epochs, args.max_encoder_epochs)
    if encoder_epochs < 1:
        raise ValueError("encoder epochs must be positive")
    encoder_seed = int(encoder_raw["seed"])
    seed_everything(encoder_seed)
    encoder_config = OverWinerModelConfig(
        architecture="gru",
        pair_embedding_size=int(encoder_raw["pair_embedding_size"]),
        hidden_size=int(encoder_raw["hidden_size"]),
        recurrent_layers=int(encoder_raw["recurrent_layers"]),
        head_size=int(encoder_raw["head_size"]),
        dropout=float(encoder_raw["dropout"]),
        seed=encoder_seed,
    )
    encoder = OverWinerSequenceModel(encoder_config).to(device)
    encoder_training = StatefulTrainingConfig(
        chunk_length=chunk_length,
        learning_rate=float(encoder_raw["learning_rate"]),
        weight_decay=float(encoder_raw["weight_decay"]),
        gradient_clip=float(encoder_raw["gradient_clip"]),
        seed=encoder_seed,
    )
    loss_raw = _mapping(encoder_raw["loss"], "encoder loss")
    loss_config = OverWinerLossConfig(**loss_raw)
    scaler = fit_train_only_robust_scaler(
        base.features,
        np.arange(inner_train.start, inner_train.stop, dtype=np.int64),
        availability=base.availability,
    )
    optimizer = build_optimizer(encoder, encoder_training)
    encoder_history: list[dict[str, object]] = []
    for epoch in range(1, encoder_epochs + 1):
        metrics = train_stateful_epoch(
            encoder,
            optimizer,
            features=base.features,
            availability=base.availability,
            terminal_net_bps=base.targets["terminal_net_bps"],
            label_mask=base.targets["label_mask"],
            scaler=scaler,
            start=inner_train.start,
            stop=inner_train.stop,
            training_config=encoder_training,
            loss_config=loss_config,
            device=device,
        )
        encoder_history.append({"epoch": epoch, **asdict(metrics)})
        print(
            f"inner encoder epoch {epoch}/{encoder_epochs}: loss={metrics.total:.6f}",
            flush=True,
        )
    december_fixed_metrics = evaluate_stateful_loss(
        encoder,
        features=base.features,
        availability=base.availability,
        terminal_net_bps=base.targets["terminal_net_bps"],
        label_mask=base.targets["label_mask"],
        scaler=scaler,
        context_start=inner_train.start,
        evaluation_start=december.start,
        evaluation_stop=december.stop,
        chunk_length=chunk_length,
        loss_config=loss_config,
        device=device,
    )
    _write_csv(output / "inner-encoder-history.csv", encoder_history)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    encoder.eval()

    head_raw = _mapping(config["timing_head"], "timing_head")
    action_count = int(head_raw["action_count"])
    if action_count != UNIQUE_ACTION_COUNT:
        raise ValueError("timing head must use the immutable 140-action vocabulary")
    head_epochs = int(head_raw["maximum_epochs"])
    if args.max_head_epochs is not None:
        head_epochs = min(head_epochs, args.max_head_epochs)
    if head_epochs < 1:
        raise ValueError("timing head epochs must be positive")
    patience = int(head_raw["epoch_patience"])
    minimum_delta = float(head_raw["minimum_delta"])
    gradient_clip = float(head_raw["gradient_clip"])
    calibration_bins = int(head_raw["calibration_bins"])

    baseline = PairConstantTimingBaseline(action_count=action_count).to(device)
    baseline_optimizer = torch.optim.AdamW(
        baseline.parameters(),
        lr=float(head_raw["baseline_learning_rate"]),
        weight_decay=0.0,
    )
    baseline_history: list[dict[str, object]] = []
    for epoch in range(1, head_epochs + 1):
        row = _train_timing_epoch(
            encoder,
            baseline,
            baseline_optimizer,
            feature_conditioned=False,
            base=base,
            set_store=set_store,
            scaler=scaler,
            train_range=inner_train,
            chunk_length=chunk_length,
            gradient_clip=gradient_clip,
            device=device,
        )
        baseline_history.append({"epoch": epoch, **row})
        print(
            f"constant baseline epoch {epoch}/{head_epochs}: loss={float(row['total']):.6f}",
            flush=True,
        )
    baseline_occurrence, baseline_conditional = _predict_timing(
        encoder,
        baseline,
        feature_conditioned=False,
        base=base,
        scaler=scaler,
        context_start=inner_train.start,
        score_range=december,
        chunk_length=chunk_length,
        device=device,
    )
    baseline_evaluation = _evaluate_predictions(
        baseline_occurrence,
        baseline_conditional,
        base,
        set_store,
        december,
        calibration_bins,
    )
    _write_csv(output / "inner-baseline-history.csv", baseline_history)

    seed_everything(encoder_seed + 1000)
    head = OverWinerTimingHead(
        encoder.config.head_size, action_count=action_count
    ).to(device)
    head_optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(head_raw["learning_rate"]),
        weight_decay=float(head_raw["weight_decay"]),
    )
    head_history: list[dict[str, object]] = []
    best_epoch = 0
    best_nll = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    for epoch in range(1, head_epochs + 1):
        train_metrics = _train_timing_epoch(
            encoder,
            head,
            head_optimizer,
            feature_conditioned=True,
            base=base,
            set_store=set_store,
            scaler=scaler,
            train_range=inner_train,
            chunk_length=chunk_length,
            gradient_clip=gradient_clip,
            device=device,
        )
        occurrence, conditional = _predict_timing(
            encoder,
            head,
            feature_conditioned=True,
            base=base,
            scaler=scaler,
            context_start=inner_train.start,
            score_range=december,
            chunk_length=chunk_length,
            device=device,
        )
        evaluation = _evaluate_predictions(
            occurrence,
            conditional,
            base,
            set_store,
            december,
            calibration_bins,
        )
        nll = evaluation.metrics.joint_set_nll
        head_history.append(
            {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{
                    f"december_{key}": value
                    for key, value in asdict(evaluation.metrics).items()
                },
            }
        )
        if nll < best_nll - minimum_delta:
            best_nll = nll
            best_epoch = epoch
            best_state = state_dict_to_cpu(head)
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(
            f"timing head epoch {epoch}/{head_epochs}: december_joint_nll={nll:.6f} "
            f"best_epoch={best_epoch}",
            flush=True,
        )
        if stale_epochs >= patience:
            break
    if best_state is None or best_epoch < 1:
        raise RuntimeError("timing head failed to produce a finite December checkpoint")
    head.load_state_dict(best_state, strict=True)
    _write_csv(output / "inner-head-history.csv", head_history)

    candidate_occurrence, candidate_conditional = _predict_timing(
        encoder,
        head,
        feature_conditioned=True,
        base=base,
        scaler=scaler,
        context_start=inner_train.start,
        score_range=december,
        chunk_length=chunk_length,
        device=device,
    )
    candidate_evaluation = _evaluate_predictions(
        candidate_occurrence,
        candidate_conditional,
        base,
        set_store,
        december,
        calibration_bins,
    )
    gate_raw = _mapping(config["gate"], "gate")
    december_gate = _bootstrap_gate(
        base.timestamps,
        december,
        candidate_evaluation,
        baseline_evaluation,
        np.asarray(set_store.target_valid) & np.asarray(base.availability),
        gate_raw,
        allow_insufficient_days=train_cap is not None,
    )
    _write_json(output / "december-gate.json", december_gate)
    if bool(_mapping(config["reporting"], "reporting")["save_compact_predictions"]):
        _save_compact_predictions(
            output / "predictions-december.npz",
            base.timestamps[december.slice()],
            candidate_occurrence,
            candidate_conditional,
        )

    summary: dict[str, object] = {
        "campaign_id": config["campaign_id"],
        "mode": "research_only_no_orders",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "smoke_overrides": {
            "max_encoder_epochs": args.max_encoder_epochs,
            "max_head_epochs": args.max_head_epochs,
            "max_rows_per_stage": args.max_rows_per_stage,
            "final_checkpoint_count": args.final_checkpoint_count,
        },
        "inner_encoder_epochs": encoder_epochs,
        "inner_encoder_december_fixed_return_loss": asdict(december_fixed_metrics),
        "selected_head_epoch": best_epoch,
        "december_gate": december_gate,
        "january_gate": None,
        "consumed_diagnostic": None,
        "important_limitations": [
            "Set targets and aligned future prices are labels/diagnostics only.",
            "This campaign scores pairs independently and does not select one pair from ten.",
            "Passing historical gates cannot grant paper, testnet, or mainnet order authority.",
            "February-June is consumed development evidence and cannot repair the model.",
        ],
    }
    if not december_gate.passed or args.selection_only:
        summary["status"] = (
            "DECEMBER_GATE_FAILED_NO_TRADE"
            if not december_gate.passed
            else "SELECTION_ONLY_STOP_NO_TRADE"
        )
        _write_json(output / "summary.json", summary)
        return 0

    final_train = _stage_range(splits.final_train, train_cap, training=True)
    january = _stage_range(splits.january_corroboration, train_cap, training=False)
    final_raw = _mapping(config["final_stage"], "final_stage")
    checkpoint_paths = [
        Path(str(item))
        for item in _sequence(final_raw["checkpoints"], "checkpoints")
    ]
    if args.final_checkpoint_count is not None:
        if args.final_checkpoint_count < 1:
            raise ValueError("final-checkpoint-count must be positive")
        checkpoint_paths = checkpoint_paths[: args.final_checkpoint_count]
    if not checkpoint_paths:
        raise ValueError("final stage requires at least one retained GRU checkpoint")

    final_prediction_sets: list[tuple[np.ndarray, np.ndarray]] = []
    final_models: list[
        tuple[OverWinerSequenceModel, OverWinerTimingHead, TrainOnlyRobustScaler]
    ] = []
    final_history: list[dict[str, object]] = []
    checkpoint_evidence: list[dict[str, object]] = []
    for checkpoint_index, checkpoint_path in enumerate(checkpoint_paths):
        final_encoder, final_scaler, evidence = _load_final_encoder(checkpoint_path, device)
        checkpoint_evidence.append(evidence)
        seed = int(cast(int, evidence["training_seed"])) + 1000
        seed_everything(seed)
        final_head = OverWinerTimingHead(
            final_encoder.config.head_size, action_count=action_count
        ).to(device)
        final_optimizer = torch.optim.AdamW(
            final_head.parameters(),
            lr=float(head_raw["learning_rate"]),
            weight_decay=float(head_raw["weight_decay"]),
        )
        for epoch in range(1, best_epoch + 1):
            timing_epoch_metrics = _train_timing_epoch(
                final_encoder,
                final_head,
                final_optimizer,
                feature_conditioned=True,
                base=base,
                set_store=set_store,
                scaler=final_scaler,
                train_range=final_train,
                chunk_length=chunk_length,
                gradient_clip=gradient_clip,
                device=device,
            )
            final_history.append(
                {
                    "checkpoint_index": checkpoint_index,
                    "checkpoint": str(checkpoint_path),
                    "epoch": epoch,
                    **timing_epoch_metrics,
                }
            )
            print(
                f"final head {checkpoint_index + 1}/{len(checkpoint_paths)} "
                f"epoch {epoch}/{best_epoch}: loss={float(timing_epoch_metrics['total']):.6f}",
                flush=True,
            )
        occurrence, conditional = _predict_timing(
            final_encoder,
            final_head,
            feature_conditioned=True,
            base=base,
            scaler=final_scaler,
            context_start=final_train.start,
            score_range=january,
            chunk_length=chunk_length,
            device=device,
        )
        final_prediction_sets.append((occurrence, conditional))
        final_models.append((final_encoder, final_head, final_scaler))
        if bool(_mapping(config["reporting"], "reporting")["save_checkpoints"]):
            torch.save(
                {
                    "timing_head_state_dict": state_dict_to_cpu(final_head),
                    "timing_head_metadata": final_head.metadata(),
                    "encoder_checkpoint_sha256": evidence["sha256"],
                    "selected_head_epochs": best_epoch,
                    "research_only": True,
                    "trade_authorized": False,
                },
                checkpoints_dir / f"timing-head-{checkpoint_index + 1}.pt",
            )
    _write_csv(output / "final-head-history.csv", final_history)
    _write_json(output / "final-encoder-evidence.json", checkpoint_evidence)
    january_occurrence, january_conditional = ensemble_factorized_probabilities(
        final_prediction_sets
    )
    january_candidate = _evaluate_predictions(
        january_occurrence,
        january_conditional,
        base,
        set_store,
        january,
        calibration_bins,
    )

    final_baseline = PairConstantTimingBaseline(action_count=action_count).to(device)
    final_baseline_optimizer = torch.optim.AdamW(
        final_baseline.parameters(),
        lr=float(head_raw["baseline_learning_rate"]),
        weight_decay=0.0,
    )
    for epoch in range(1, head_epochs + 1):
        _train_timing_epoch(
            final_models[0][0],
            final_baseline,
            final_baseline_optimizer,
            feature_conditioned=False,
            base=base,
            set_store=set_store,
            scaler=final_models[0][2],
            train_range=final_train,
            chunk_length=chunk_length,
            gradient_clip=gradient_clip,
            device=device,
        )
        print(
            f"final constant baseline epoch {epoch}/{head_epochs}",
            flush=True,
        )
    january_baseline_occurrence, january_baseline_conditional = _predict_timing(
        final_models[0][0],
        final_baseline,
        feature_conditioned=False,
        base=base,
        scaler=final_models[0][2],
        context_start=final_train.start,
        score_range=january,
        chunk_length=chunk_length,
        device=device,
    )
    january_baseline = _evaluate_predictions(
        january_baseline_occurrence,
        january_baseline_conditional,
        base,
        set_store,
        january,
        calibration_bins,
    )
    january_gate = _bootstrap_gate(
        base.timestamps,
        january,
        january_candidate,
        january_baseline,
        np.asarray(set_store.target_valid) & np.asarray(base.availability),
        gate_raw,
        allow_insufficient_days=train_cap is not None,
    )
    reporting_raw = _mapping(config["reporting"], "reporting")
    extra_friction = [
        float(item)
        for item in _sequence(reporting_raw["extra_friction_bps"], "extra friction")
    ]
    january_economic = _economic_map_diagnostics(
        january_occurrence,
        january_conditional,
        set_store,
        january,
        extra_friction,
    )
    _write_json(output / "january-gate.json", january_gate)
    _write_json(output / "january-economic-diagnostic.json", january_economic)
    if bool(reporting_raw["save_compact_predictions"]):
        _save_compact_predictions(
            output / "predictions-january.npz",
            base.timestamps[january.slice()],
            january_occurrence,
            january_conditional,
        )
    summary["january_gate"] = january_gate
    summary["january_economic_diagnostic"] = january_economic

    allow_consumed = bool(final_raw["allow_consumed_february_june_diagnostic"])
    if january_gate.passed and allow_consumed:
        diagnostic = _stage_range(splits.consumed_diagnostic, train_cap, training=False)
        diagnostic_sets: list[tuple[np.ndarray, np.ndarray]] = []
        for final_encoder, final_head, final_scaler in final_models:
            diagnostic_sets.append(
                _predict_timing(
                    final_encoder,
                    final_head,
                    feature_conditioned=True,
                    base=base,
                    scaler=final_scaler,
                    context_start=final_train.start,
                    score_range=diagnostic,
                    chunk_length=chunk_length,
                    device=device,
                )
            )
        diagnostic_occurrence, diagnostic_conditional = ensemble_factorized_probabilities(
            diagnostic_sets
        )
        diagnostic_evaluation = _evaluate_predictions(
            diagnostic_occurrence,
            diagnostic_conditional,
            base,
            set_store,
            diagnostic,
            calibration_bins,
        )
        diagnostic_economic = _economic_map_diagnostics(
            diagnostic_occurrence,
            diagnostic_conditional,
            set_store,
            diagnostic,
            extra_friction,
        )
        summary["consumed_diagnostic"] = {
            "metrics": diagnostic_evaluation.metrics,
            "economic": diagnostic_economic,
            "may_not_repair_model": True,
        }
        if bool(reporting_raw["save_compact_predictions"]):
            _save_compact_predictions(
                output / "predictions-consumed-february-june.npz",
                base.timestamps[diagnostic.slice()],
                diagnostic_occurrence,
                diagnostic_conditional,
            )
    summary["status"] = (
        "JANUARY_GATE_PASSED_RESEARCH_ONLY_NO_TRADE"
        if january_gate.passed
        else "JANUARY_GATE_FAILED_NO_TRADE"
    )
    _write_json(output / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

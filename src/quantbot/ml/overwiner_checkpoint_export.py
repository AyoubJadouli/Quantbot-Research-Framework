from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from quantbot.ml.overwiner import OverWinerArrayStore, TrainOnlyRobustScaler
from quantbot.ml.overwiner_model import (
    SUPPORTED_ARCHITECTURES,
    Architecture,
    OverWinerModelConfig,
    OverWinerSequenceModel,
)
from quantbot.ml.overwiner_training import predict_statefully

PREDICTION_NAMES = (
    "mean_net_bps",
    "net_quantiles_bps",
    "p_positive",
    "p_net_ge_30",
)


@dataclass(frozen=True)
class LoadedResearchCheckpoint:
    model: OverWinerSequenceModel
    scaler: TrainOnlyRobustScaler
    architecture: Architecture
    training_seed: int
    training_epochs: int
    checkpoint_sha256: str


@dataclass(frozen=True)
class PredictionExportEvidence:
    checkpoint: str
    checkpoint_sha256: str
    dataset_dir: str
    split_file: str
    split_name: str
    architecture: str
    training_seed: int
    training_epochs: int
    context_start_index: int
    prediction_start_index: int
    prediction_stop_index_exclusive: int
    rows: int
    period_start: str
    period_end_inclusive: str
    persisted_recurrent_state_used: bool
    target_arrays_read: bool
    research_only: bool
    trade_authorized: bool
    operational_action: str


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return cast(Mapping[str, Any], value)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp_iso(timestamp_ns: int) -> str:
    return str(np.datetime64(int(timestamp_ns), "ns")) + "Z"


def _model_config(payload: Mapping[str, Any]) -> OverWinerModelConfig:
    metadata = _mapping(payload.get("model_config"), "model_config")
    if metadata.get("model_family") != "overwiner_shared_pair_causal_sequence":
        raise ValueError("checkpoint model family is not OverWiner causal sequence")
    raw = _mapping(metadata.get("config"), "model_config.config")
    architecture_raw = raw.get("architecture")
    if architecture_raw not in SUPPORTED_ARCHITECTURES:
        raise ValueError("checkpoint architecture is unsupported")
    architecture = cast(Architecture, architecture_raw)
    return OverWinerModelConfig(
        architecture=architecture,
        feature_count=_integer(raw.get("feature_count"), "feature_count"),
        pair_count=_integer(raw.get("pair_count"), "pair_count"),
        pair_embedding_size=_integer(raw.get("pair_embedding_size"), "pair_embedding_size"),
        hidden_size=_integer(raw.get("hidden_size"), "hidden_size"),
        recurrent_layers=_integer(raw.get("recurrent_layers"), "recurrent_layers"),
        head_size=_integer(raw.get("head_size"), "head_size"),
        dropout=_number(raw.get("dropout"), "dropout"),
        seed=_integer(raw.get("seed"), "seed"),
    )


def _checkpoint_array(value: object, name: str) -> np.ndarray:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"checkpoint {name} must be a tensor")
    result = value.detach().cpu().numpy().astype(np.float32, copy=True)
    if result.ndim != 2 or not bool(np.isfinite(result).all()):
        raise ValueError(f"checkpoint {name} must be a finite matrix")
    return result


def load_research_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device | None = None,
) -> LoadedResearchCheckpoint:
    path = Path(checkpoint_path)
    target_device = device or torch.device("cpu")
    if target_device.type != "cpu":
        raise ValueError("checkpoint export is restricted to deterministic CPU inference")
    raw_payload = torch.load(path, map_location="cpu", weights_only=True)
    payload = _mapping(raw_payload, "checkpoint")
    if payload.get("research_only") is not True or payload.get("trade_authorized") is not False:
        raise ValueError("checkpoint must be research-only and explicitly non-authoritative")

    config = _model_config(payload)
    seed = _integer(payload.get("training_seed"), "training_seed")
    epochs = _integer(payload.get("training_epochs"), "training_epochs")
    if seed != config.seed or epochs < 1:
        raise ValueError("checkpoint training metadata does not match model configuration")

    median = _checkpoint_array(payload.get("scaler_median"), "scaler_median")
    scale = _checkpoint_array(payload.get("scaler_scale"), "scaler_scale")
    expected_shape = (config.pair_count, config.feature_count)
    if median.shape != expected_shape or scale.shape != expected_shape:
        raise ValueError("checkpoint scaler shape does not match model inputs")
    if bool(np.any(scale <= 0.0)):
        raise ValueError("checkpoint scaler scale must be strictly positive")
    scaler = TrainOnlyRobustScaler(
        median=median,
        scale=scale,
        clip=_number(payload.get("scaler_clip"), "scaler_clip"),
    )

    state_dict = _mapping(payload.get("model_state_dict"), "model_state_dict")
    model = OverWinerSequenceModel(config).to(target_device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return LoadedResearchCheckpoint(
        model=model,
        scaler=scaler,
        architecture=config.architecture,
        training_seed=seed,
        training_epochs=epochs,
        checkpoint_sha256=_sha256_file(path),
    )


def load_split_bounds(
    split_file: str | Path,
    split_name: str,
    timestamps_ns: np.ndarray,
) -> tuple[int, int]:
    path = Path(split_file)
    raw = json.loads(path.read_text(encoding="utf-8"))
    splits = _mapping(raw, "split file")
    split = _mapping(splits.get(split_name), f"split {split_name!r}")
    start = _integer(split.get("start_index"), "start_index")
    stop = _integer(split.get("stop_index_exclusive"), "stop_index_exclusive")
    rows = _integer(split.get("rows"), "rows")
    if not 0 < start < stop <= len(timestamps_ns) or rows != stop - start:
        raise ValueError("split bounds are invalid for the dataset")
    if split.get("start") != _timestamp_iso(int(timestamps_ns[start])):
        raise ValueError("split start timestamp does not match the dataset")
    if split.get("end_inclusive") != _timestamp_iso(int(timestamps_ns[stop - 1])):
        raise ValueError("split end timestamp does not match the dataset")
    return start, stop


def save_prediction_artifact(
    output_path: str | Path,
    timestamps_ns: np.ndarray,
    outputs: Mapping[str, np.ndarray],
) -> None:
    path = Path(output_path)
    timestamps = np.asarray(timestamps_ns, dtype=np.int64)
    if timestamps.ndim != 1 or len(timestamps) == 0:
        raise ValueError("prediction timestamps must be a non-empty vector")
    missing = set(PREDICTION_NAMES).difference(outputs)
    if missing:
        raise ValueError(f"prediction outputs are missing: {sorted(missing)}")
    values = {name: np.asarray(outputs[name], dtype=np.float32) for name in PREDICTION_NAMES}
    if any(array.shape[0] != len(timestamps) for array in values.values()):
        raise ValueError("prediction output rows do not match timestamps")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        timestamps_ns=timestamps,
        mean_net_bps=values["mean_net_bps"],
        net_quantiles_bps=values["net_quantiles_bps"],
        p_positive=values["p_positive"],
        p_net_ge_30=values["p_net_ge_30"],
    )


def export_checkpoint_predictions(
    *,
    checkpoint_path: str | Path,
    dataset_dir: str | Path,
    split_file: str | Path,
    split_name: str,
    output_path: str | Path,
    chunk_length: int = 2048,
    device: torch.device | None = None,
) -> PredictionExportEvidence:
    if chunk_length < 1:
        raise ValueError("chunk_length must be positive")
    target_device = device or torch.device("cpu")
    store = OverWinerArrayStore.open(dataset_dir)
    checkpoint = load_research_checkpoint(checkpoint_path, device=target_device)
    if checkpoint.model.config.feature_count != store.feature_count:
        raise ValueError("checkpoint feature count does not match dataset")
    start, stop = load_split_bounds(split_file, split_name, store.timestamps)

    # Never use recurrent_state_after_dataset here. It is later than January and would leak.
    # Replay only causal features from the beginning of the store up to the requested split.
    outputs = predict_statefully(
        checkpoint.model,
        features=store.features,
        availability=store.availability,
        scaler=checkpoint.scaler,
        context_start=0,
        prediction_start=start,
        prediction_stop=stop,
        chunk_length=chunk_length,
        device=target_device,
    )
    save_prediction_artifact(output_path, store.timestamps[start:stop], outputs)
    evidence = PredictionExportEvidence(
        checkpoint=str(checkpoint_path),
        checkpoint_sha256=checkpoint.checkpoint_sha256,
        dataset_dir=str(dataset_dir),
        split_file=str(split_file),
        split_name=split_name,
        architecture=checkpoint.architecture,
        training_seed=checkpoint.training_seed,
        training_epochs=checkpoint.training_epochs,
        context_start_index=0,
        prediction_start_index=start,
        prediction_stop_index_exclusive=stop,
        rows=stop - start,
        period_start=_timestamp_iso(int(store.timestamps[start])),
        period_end_inclusive=_timestamp_iso(int(store.timestamps[stop - 1])),
        persisted_recurrent_state_used=False,
        target_arrays_read=False,
        research_only=True,
        trade_authorized=False,
        operational_action="NO_TRADE",
    )
    evidence_path = Path(output_path).with_suffix(".json")
    evidence_path.write_text(
        json.dumps(asdict(evidence), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return evidence


__all__ = [
    "LoadedResearchCheckpoint",
    "PREDICTION_NAMES",
    "PredictionExportEvidence",
    "export_checkpoint_predictions",
    "load_research_checkpoint",
    "load_split_bounds",
    "save_prediction_artifact",
]

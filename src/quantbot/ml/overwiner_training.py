from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from quantbot.ml.overwiner import TrainOnlyRobustScaler
from quantbot.ml.overwiner_model import (
    QUANTILE_LEVELS,
    OverWinerLossConfig,
    OverWinerSequenceModel,
    distributional_loss,
    outputs_to_numpy,
)


@dataclass(frozen=True)
class StatefulTrainingConfig:
    chunk_length: int = 2048
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0
    seed: int = 20260702

    def __post_init__(self) -> None:
        if self.chunk_length < 1:
            raise ValueError("chunk_length must be positive")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("optimizer parameters are invalid")
        if self.gradient_clip <= 0.0:
            raise ValueError("gradient_clip must be positive")


@dataclass(frozen=True)
class StatefulEpochMetrics:
    total: float
    mean: float
    quantile: float
    positive_bce: float
    goal30_bce: float
    valid_pair_rows: int
    chunks: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _normalized_chunk(
    features: np.ndarray,
    availability: np.ndarray,
    scaler: TrainOnlyRobustScaler,
    start: int,
    stop: int,
    device: torch.device,
) -> torch.Tensor:
    raw = np.asarray(features[start:stop], dtype="float32")
    valid = np.asarray(availability[start:stop], dtype=bool)
    if bool(np.any(valid[..., None] & ~np.isfinite(raw))):
        raise ValueError("available model features must be finite")
    normalized = scaler.transform(raw, availability=valid)
    return torch.from_numpy(normalized[None]).to(device)


def _target_chunk(
    terminal_net_bps: np.ndarray,
    label_mask: np.ndarray,
    availability: np.ndarray,
    start: int,
    stop: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_values = np.array(terminal_net_bps[start:stop], dtype="float32", copy=True)
    target = torch.from_numpy(target_values[None]).to(device)
    mask = np.asarray(label_mask[start:stop], dtype=bool) & np.asarray(
        availability[start:stop], dtype=bool
    )
    if bool(np.any(mask[..., None] & ~np.isfinite(np.asarray(terminal_net_bps[start:stop])))):
        raise ValueError("valid terminal-return targets must be finite")
    return target, torch.from_numpy(mask[None]).to(device)


def _aggregate_metrics(
    sums: dict[str, float], valid_pair_rows: int, chunks: int
) -> StatefulEpochMetrics:
    if valid_pair_rows < 1:
        raise ValueError("stateful epoch contains no valid labeled pair rows")
    denominator = valid_pair_rows
    return StatefulEpochMetrics(
        total=sums["total"] / denominator,
        mean=sums["mean"] / denominator,
        quantile=sums["quantile"] / denominator,
        positive_bce=sums["positive_bce"] / denominator,
        goal30_bce=sums["goal30_bce"] / denominator,
        valid_pair_rows=valid_pair_rows,
        chunks=chunks,
    )


def train_stateful_epoch(
    model: OverWinerSequenceModel,
    optimizer: torch.optim.Optimizer,
    *,
    features: np.ndarray,
    availability: np.ndarray,
    terminal_net_bps: np.ndarray,
    label_mask: np.ndarray,
    scaler: TrainOnlyRobustScaler,
    start: int,
    stop: int,
    training_config: StatefulTrainingConfig,
    loss_config: OverWinerLossConfig,
    device: torch.device,
) -> StatefulEpochMetrics:
    if not 0 <= start < stop <= len(features):
        raise ValueError("invalid training range")
    model.train()
    state = None
    sums = {name: 0.0 for name in ("total", "mean", "quantile", "positive_bce", "goal30_bce")}
    valid_pair_rows = 0
    chunks = 0
    for chunk_start in range(start, stop, training_config.chunk_length):
        chunk_stop = min(chunk_start + training_config.chunk_length, stop)
        x = _normalized_chunk(features, availability, scaler, chunk_start, chunk_stop, device)
        target, mask = _target_chunk(
            terminal_net_bps,
            label_mask,
            availability,
            chunk_start,
            chunk_stop,
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        outputs, next_state = model(x, state)
        if bool(mask.any()):
            loss, parts = distributional_loss(
                outputs,
                target,
                mask,
                config=loss_config,
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("training loss became non-finite")
            loss.backward()  # type: ignore[no-untyped-call]
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), training_config.gradient_clip
            )
            if not bool(torch.isfinite(gradient_norm)):
                raise FloatingPointError("training gradient became non-finite")
            optimizer.step()
            weight = int(mask.sum())
            for name in sums:
                sums[name] += parts[name] * weight
            valid_pair_rows += weight
        state = model.detach_state(next_state)
        chunks += 1
    return _aggregate_metrics(sums, valid_pair_rows, chunks)


def _replay_state(
    model: OverWinerSequenceModel,
    *,
    features: np.ndarray,
    availability: np.ndarray,
    scaler: TrainOnlyRobustScaler,
    start: int,
    stop: int,
    chunk_length: int,
    device: torch.device,
    state: Any = None,
) -> Any:
    with torch.no_grad():
        for chunk_start in range(start, stop, chunk_length):
            chunk_stop = min(chunk_start + chunk_length, stop)
            x = _normalized_chunk(features, availability, scaler, chunk_start, chunk_stop, device)
            _, state = model(x, state)
            state = model.detach_state(state)
    return state


def replay_state(
    model: OverWinerSequenceModel,
    *,
    features: np.ndarray,
    availability: np.ndarray,
    scaler: TrainOnlyRobustScaler,
    start: int,
    stop: int,
    chunk_length: int,
    device: torch.device,
    state: Any = None,
) -> Any:
    """Causally replay every feature row and return a detached recurrent state."""

    if not 0 <= start <= stop <= len(features):
        raise ValueError("invalid state replay range")
    model.eval()
    return _replay_state(
        model,
        features=features,
        availability=availability,
        scaler=scaler,
        start=start,
        stop=stop,
        chunk_length=chunk_length,
        device=device,
        state=state,
    )


def evaluate_stateful_loss(
    model: OverWinerSequenceModel,
    *,
    features: np.ndarray,
    availability: np.ndarray,
    terminal_net_bps: np.ndarray,
    label_mask: np.ndarray,
    scaler: TrainOnlyRobustScaler,
    context_start: int,
    evaluation_start: int,
    evaluation_stop: int,
    chunk_length: int,
    loss_config: OverWinerLossConfig,
    device: torch.device,
) -> StatefulEpochMetrics:
    if not 0 <= context_start <= evaluation_start < evaluation_stop <= len(features):
        raise ValueError("invalid evaluation/context range")
    model.eval()
    state = _replay_state(
        model,
        features=features,
        availability=availability,
        scaler=scaler,
        start=context_start,
        stop=evaluation_start,
        chunk_length=chunk_length,
        device=device,
    )
    sums = {name: 0.0 for name in ("total", "mean", "quantile", "positive_bce", "goal30_bce")}
    valid_pair_rows = 0
    chunks = 0
    with torch.no_grad():
        for chunk_start in range(evaluation_start, evaluation_stop, chunk_length):
            chunk_stop = min(chunk_start + chunk_length, evaluation_stop)
            x = _normalized_chunk(features, availability, scaler, chunk_start, chunk_stop, device)
            target, mask = _target_chunk(
                terminal_net_bps,
                label_mask,
                availability,
                chunk_start,
                chunk_stop,
                device,
            )
            outputs, state = model(x, state)
            state = model.detach_state(state)
            if bool(mask.any()):
                _, parts = distributional_loss(
                    outputs,
                    target,
                    mask,
                    config=loss_config,
                )
                weight = int(mask.sum())
                for name in sums:
                    sums[name] += parts[name] * weight
                valid_pair_rows += weight
            chunks += 1
    return _aggregate_metrics(sums, valid_pair_rows, chunks)


def predict_statefully(
    model: OverWinerSequenceModel,
    *,
    features: np.ndarray,
    availability: np.ndarray,
    scaler: TrainOnlyRobustScaler,
    context_start: int,
    prediction_start: int,
    prediction_stop: int,
    chunk_length: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    if not 0 <= context_start <= prediction_start < prediction_stop <= len(features):
        raise ValueError("invalid prediction/context range")
    model.eval()
    state = _replay_state(
        model,
        features=features,
        availability=availability,
        scaler=scaler,
        start=context_start,
        stop=prediction_start,
        chunk_length=chunk_length,
        device=device,
    )
    collected: dict[str, list[np.ndarray]] = {
        "mean_net_bps": [],
        "net_quantiles_bps": [],
        "p_positive": [],
        "p_net_ge_30": [],
    }
    with torch.no_grad():
        for chunk_start in range(prediction_start, prediction_stop, chunk_length):
            chunk_stop = min(chunk_start + chunk_length, prediction_stop)
            x = _normalized_chunk(features, availability, scaler, chunk_start, chunk_stop, device)
            outputs, state = model(x, state)
            state = model.detach_state(state)
            converted = outputs_to_numpy(outputs)
            for name in collected:
                collected[name].append(converted[name][0])
    return {
        name: np.concatenate(parts, axis=0) if parts else np.empty(0)
        for name, parts in collected.items()
    }


def quantile_coverage_metrics(
    predicted_quantiles_bps: np.ndarray,
    realized_net_bps: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float]:
    predicted = np.asarray(predicted_quantiles_bps)
    realized = np.asarray(realized_net_bps)
    mask = np.asarray(valid_mask, dtype=bool)
    if predicted.shape != (*realized.shape, len(QUANTILE_LEVELS)):
        raise ValueError("predicted quantiles do not match realized targets")
    if mask.shape != realized.shape or not bool(mask.any()):
        raise ValueError("quantile coverage requires a non-empty aligned valid mask")
    expanded = np.broadcast_to(mask[..., None], predicted.shape)
    errors: list[float] = []
    result: dict[str, float] = {}
    for index, level in enumerate(QUANTILE_LEVELS):
        usable = expanded[..., index]
        coverage = float(np.mean(realized[usable] <= predicted[..., index][usable]))
        result[f"coverage_q{int(level * 100):02d}"] = coverage
        errors.append(abs(coverage - level))
    result["mean_absolute_coverage_error"] = float(np.mean(errors))
    result["maximum_absolute_coverage_error"] = float(np.max(errors))
    return result


def state_dict_to_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def recurrent_state_to_cpu(state: Any) -> Any:
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(recurrent_state_to_cpu(value) for value in state)
    if isinstance(state, torch.Tensor):
        return state.detach().cpu().clone()
    raise TypeError("unsupported recurrent state type")


def build_optimizer(
    model: torch.nn.Module, config: StatefulTrainingConfig
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def training_metadata(
    config: StatefulTrainingConfig,
    loss_config: OverWinerLossConfig,
) -> dict[str, object]:
    return {"training": asdict(config), "loss": asdict(loss_config)}


__all__ = [
    "StatefulEpochMetrics",
    "StatefulTrainingConfig",
    "build_optimizer",
    "evaluate_stateful_loss",
    "predict_statefully",
    "quantile_coverage_metrics",
    "recurrent_state_to_cpu",
    "replay_state",
    "seed_everything",
    "state_dict_to_cpu",
    "train_stateful_epoch",
    "training_metadata",
]

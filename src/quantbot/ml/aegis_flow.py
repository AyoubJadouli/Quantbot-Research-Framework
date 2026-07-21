from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AegisFlowTrainingConfig:
    hidden_channels: int = 64
    tcn_blocks: int = 4
    kernel_size: int = 5
    dropout: float = 0.20
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 256
    epochs: int = 30
    early_stopping_patience: int = 5
    seed: int = 20260701


def _require_torch():
    try:
        import torch
        from torch import nn
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "AegisFlow training requires the optional torch dependencies: "
            "python -m pip install -e '.[torch]' --no-build-isolation"
        ) from exc
    return torch, nn


def build_model(input_features: int, config: AegisFlowTrainingConfig):
    torch, nn = _require_torch()

    class ResidualTcnBlock(nn.Module):
        def __init__(self, channels: int, dilation: int) -> None:
            super().__init__()
            padding = (config.kernel_size - 1) * dilation
            self.padding = padding
            self.net = nn.Sequential(
                nn.Conv1d(
                    channels,
                    channels,
                    config.kernel_size,
                    dilation=dilation,
                    padding=padding,
                ),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Conv1d(channels, channels, 1),
            )
            self.norm = nn.LayerNorm(channels)

        def forward(self, values):
            residual = values
            transformed = self.net(values)
            if self.padding:
                transformed = transformed[:, :, : -self.padding]
            return self.norm((residual + transformed).transpose(1, 2)).transpose(1, 2)

    class AegisFlowNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_projection = nn.Sequential(
                nn.Conv1d(input_features, config.hidden_channels, 1),
                nn.GELU(),
            )
            self.temporal = nn.Sequential(
                *[
                    ResidualTcnBlock(config.hidden_channels, 2**index)
                    for index in range(config.tcn_blocks)
                ]
            )
            self.shared = nn.Sequential(
                nn.Linear(config.hidden_channels, config.hidden_channels),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.fill_head = nn.Linear(config.hidden_channels, 1)
            self.outcome_head = nn.Linear(config.hidden_channels, 3)
            self.regression_head = nn.Linear(config.hidden_channels, 3)

        def forward(self, values):
            encoded = self.temporal(self.input_projection(values.transpose(1, 2)))
            shared = self.shared(encoded[:, :, -1])
            return {
                "fill_logit": self.fill_head(shared).squeeze(-1),
                "outcome_logits": self.outcome_head(shared),
                "regression": self.regression_head(shared),
            }

    return AegisFlowNet(), torch, nn


def _chronological_split(times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(times)
    train_boundary = int(times[order[int(len(order) * 0.70)]])
    test_boundary = int(times[order[int(len(order) * 0.85)]])
    embargo_ns = 5 * 60 * 60 * 1_000_000_000
    train = np.flatnonzero(times < train_boundary - embargo_ns)
    validation = np.flatnonzero((times >= train_boundary) & (times < test_boundary - embargo_ns))
    test = np.flatnonzero(times >= test_boundary)
    return train, validation, test


def train_dataset(
    dataset_path: Path,
    output_path: Path,
    config: AegisFlowTrainingConfig,
) -> dict[str, Any]:
    torch, _ = _require_torch()
    data = np.load(dataset_path, allow_pickle=False)
    metadata_path = dataset_path.with_suffix(dataset_path.suffix + ".json")
    dataset_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    )
    features = data["features"].astype(np.float32)
    if features.ndim != 3 or len(features) < 300:
        raise ValueError("dataset needs at least 300 sequence samples shaped [N,T,F]")
    model, torch, nn = build_model(features.shape[2], config)
    decision_times = data["decision_time_ns"].astype(np.int64)
    train_idx, validation_idx, test_idx = _chronological_split(decision_times)
    if min(len(train_idx), len(validation_idx), len(test_idx)) == 0:
        raise ValueError("purged chronological train/validation/test split is empty")

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    mean = features[train_idx].mean(axis=(0, 1), keepdims=True)
    std = features[train_idx].std(axis=(0, 1), keepdims=True)
    std[std < 1e-6] = 1.0
    features = (features - mean) / std

    fill = data["entry_filled"].astype(np.float32)
    outcome = data["outcome_class"].astype(np.int64)
    regression = np.stack(
        [
            data["timeout_bps"].astype(np.float32),
            data["mfe_bps"].astype(np.float32),
            data["mae_bps"].astype(np.float32),
        ],
        axis=1,
    )
    regression = np.clip(regression, -500.0, 500.0) / 100.0

    filled_train = fill[train_idx] > 0.5
    if int(filled_train.sum()) < 50:
        raise ValueError("training split needs at least 50 filled-entry samples")
    observed_outcomes = np.bincount(outcome[train_idx][filled_train], minlength=3)
    if np.any(observed_outcomes < 10):
        raise ValueError(
            "training split needs at least 10 examples of TP-first, stop-first, and timeout"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    bce = nn.BCEWithLogitsLoss()
    class_counts = observed_outcomes
    class_weights = class_counts.sum() / np.maximum(class_counts, 1)
    class_weights = class_weights / class_weights.mean()
    cross_entropy = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    regression_loss = nn.SmoothL1Loss()

    def tensors(indices: np.ndarray):
        return (
            torch.tensor(features[indices], dtype=torch.float32),
            torch.tensor(fill[indices], dtype=torch.float32),
            torch.tensor(outcome[indices], dtype=torch.long),
            torch.tensor(regression[indices], dtype=torch.float32),
        )

    train_tensors = tensors(train_idx)
    validation_tensors = tensors(validation_idx)
    best_state: dict[str, Any] | None = None
    best_validation = float("inf")
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(config.epochs):
        model.train()
        permutation = torch.randperm(len(train_idx))
        losses: list[float] = []
        for start in range(0, len(permutation), config.batch_size):
            batch = permutation[start : start + config.batch_size]
            x, y_fill, y_outcome, y_regression = (tensor[batch] for tensor in train_tensors)
            prediction = model(x)
            conditional = y_fill > 0.5
            loss = bce(prediction["fill_logit"], y_fill)
            if conditional.any():
                loss = loss + cross_entropy(
                    prediction["outcome_logits"][conditional], y_outcome[conditional]
                )
                loss = loss + DecimalLoss.scale * regression_loss(
                    prediction["regression"][conditional], y_regression[conditional]
                )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        model.eval()
        with torch.no_grad():
            x, y_fill, y_outcome, y_regression = validation_tensors
            prediction = model(x)
            conditional = y_fill > 0.5
            validation_loss = bce(prediction["fill_logit"], y_fill)
            if conditional.any():
                validation_loss = validation_loss + cross_entropy(
                    prediction["outcome_logits"][conditional], y_outcome[conditional]
                )
                validation_loss = validation_loss + DecimalLoss.scale * regression_loss(
                    prediction["regression"][conditional], y_regression[conditional]
                )
            validation_value = float(validation_loss)
        history.append(
            {
                "epoch": float(epoch + 1),
                "train_loss": float(np.mean(losses)),
                "validation_loss": validation_value,
            }
        )
        if validation_value < best_validation:
            best_validation = validation_value
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.early_stopping_patience:
                break

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prediction = model(torch.tensor(features[test_idx], dtype=torch.float32))
        fill_probability = torch.sigmoid(prediction["fill_logit"]).numpy()
        outcome_probability = torch.softmax(prediction["outcome_logits"], dim=1).numpy()
    fill_prediction = fill_probability >= 0.5
    fill_accuracy = float((fill_prediction == (fill[test_idx] > 0.5)).mean())
    conditional = fill[test_idx] > 0.5
    outcome_accuracy = (
        float(
            (
                outcome_probability[conditional].argmax(axis=1) == outcome[test_idx][conditional]
            ).mean()
        )
        if conditional.any()
        else 0.0
    )
    metadata = {
        "model_family": "deeplob_tcn_competing_risks",
        "research_only": True,
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "samples": int(len(features)),
        "train_samples": int(len(train_idx)),
        "validation_samples": int(len(validation_idx)),
        "test_samples": int(len(test_idx)),
        "input_features": int(features.shape[2]),
        "sequence_length": int(features.shape[1]),
        "feature_names": dataset_metadata.get("feature_names", []),
        "symbols": dataset_metadata.get("symbols", []),
        "config": asdict(config),
        "best_validation_loss": best_validation,
        "test_fill_accuracy": fill_accuracy,
        "test_outcome_accuracy_conditional_on_fill": outcome_accuracy,
        "history": history,
        "warning": "Research checkpoint only; accuracy is not profitability or promotion evidence.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "feature_mean": mean.astype(np.float32),
            "feature_std": std.astype(np.float32),
            "metadata": metadata,
        },
        output_path,
    )
    output_path.with_suffix(output_path.suffix + ".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


class AegisFlowCheckpointPredictor:
    def __init__(self, checkpoint_path: Path) -> None:
        torch, _ = _require_torch()
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        metadata = dict(payload["metadata"])
        training_config = AegisFlowTrainingConfig(**metadata["config"])
        self.model, self.torch, _ = build_model(int(metadata["input_features"]), training_config)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.mean = np.asarray(payload["feature_mean"], dtype=np.float32)
        self.std = np.asarray(payload["feature_std"], dtype=np.float32)
        self.metadata = metadata
        self.feature_names = [str(name) for name in metadata.get("feature_names", [])]
        self.symbols = [str(symbol) for symbol in metadata.get("symbols", [])]
        self.sequence_length = int(metadata["sequence_length"])
        if len(self.feature_names) != int(metadata["input_features"]):
            raise ValueError("checkpoint feature schema is missing or inconsistent")

    def predict_sequence(self, sequence: np.ndarray) -> dict[str, float]:
        if sequence.shape != (self.sequence_length, len(self.feature_names)):
            raise ValueError("runtime feature sequence does not match checkpoint schema")
        normalized = (sequence.astype(np.float32) - self.mean[0]) / self.std[0]
        tensor = self.torch.tensor(normalized[None, :, :], dtype=self.torch.float32)
        with self.torch.no_grad():
            prediction = self.model(tensor)
            p_fill = float(self.torch.sigmoid(prediction["fill_logit"])[0])
            outcome = self.torch.softmax(prediction["outcome_logits"], dim=1)[0].numpy()
            regression = prediction["regression"][0].numpy() * 100.0
        entropy = float(-(outcome * np.log(np.clip(outcome, 1e-9, 1.0))).sum() / np.log(3.0))
        return {
            "p_entry": p_fill,
            "p_tp": float(outcome[0]),
            "p_stop": float(outcome[1]),
            "p_timeout": float(outcome[2]),
            "timeout_bps": float(regression[0]),
            "mfe": max(0.0, float(regression[1])),
            "mae": max(0.0, float(regression[2])),
            "uncertainty": entropy,
        }


class DecimalLoss:
    scale = 0.25


def sha256_file(path: Path) -> str:
    from hashlib import sha256

    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

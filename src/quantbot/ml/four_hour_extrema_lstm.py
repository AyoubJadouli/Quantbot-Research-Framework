from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from quantbot.ml.overwiner import TrainOnlyRobustScaler

PAIR_COUNT = 10
FEATURE_COUNT = 48
SEQUENCE_LENGTH = 60
PAIR_PROJECTION_SIZE = 8
INPUT_PROJECTION_SIZE = 64
LSTM_HIDDEN_SIZE = 32
HEAD_SIZE = 64
QUANTILE_LEVELS = (0.10, 0.50, 0.90)
TARGET_SCALE_BPS = 100.0
DEFAULT_SEED = 20260704
ONE_MINUTE_NS = 60_000_000_000

# Keep one scaler implementation for all synchronized OverWiner-derived panels. Its
# fit method receives explicit training indices, so a score fold cannot affect the
# medians or interquartile ranges.
TrainingOnlyRobustScaler: TypeAlias = TrainOnlyRobustScaler


@dataclass(frozen=True)
class FourHourExtremaLSTMConfig:
    pair_count: int = PAIR_COUNT
    feature_count: int = FEATURE_COUNT
    pair_projection_size: int = PAIR_PROJECTION_SIZE
    input_projection_size: int = INPUT_PROJECTION_SIZE
    hidden_size: int = LSTM_HIDDEN_SIZE
    recurrent_layers: int = 1
    head_size: int = HEAD_SIZE
    dropout: float = 0.10
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        dimensions = (
            self.pair_count,
            self.feature_count,
            self.pair_projection_size,
            self.input_projection_size,
            self.hidden_size,
            self.recurrent_layers,
            self.head_size,
        )
        frozen = (
            PAIR_COUNT,
            FEATURE_COUNT,
            PAIR_PROJECTION_SIZE,
            INPUT_PROJECTION_SIZE,
            LSTM_HIDDEN_SIZE,
            1,
            HEAD_SIZE,
        )
        if dimensions != frozen:
            raise ValueError("the four-hour extrema LSTM architecture is frozen")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class FourHourExtremaLossConfig:
    entry_weight: float = 0.35
    exit_weight: float = 0.25
    quantile_weight: float = 0.40
    target_clip_bps: float = 500.0

    def __post_init__(self) -> None:
        weights = (self.entry_weight, self.exit_weight, self.quantile_weight)
        if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
            raise ValueError("loss weights must be non-negative with a positive sum")
        if self.target_clip_bps <= 0.0:
            raise ValueError("target_clip_bps must be positive")


@dataclass(frozen=True)
class FourHourExtremaTrainingConfig:
    epochs: int = 3
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0
    maximum_training_rows: int | None = 60_000
    positive_weight_cap: float = 30.0
    torch_threads: int = 8
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("optimizer parameters are invalid")
        if self.gradient_clip <= 0.0:
            raise ValueError("gradient_clip must be positive")
        if self.maximum_training_rows is not None and self.maximum_training_rows < 1:
            raise ValueError("maximum_training_rows must be positive when set")
        if self.positive_weight_cap < 1.0:
            raise ValueError("positive_weight_cap must be at least one")
        if self.torch_threads < 1:
            raise ValueError("torch_threads must be positive")


@dataclass(frozen=True)
class FourHourExtremaEpochMetrics:
    epoch: int
    total: float
    entry_bce: float
    exit_bce: float
    quantile_pinball: float
    samples: int
    batches: int


@dataclass(frozen=True)
class FourHourExtremaPredictions:
    end_indices: NDArray[np.int64]
    entry_probability: NDArray[np.float32]
    exit_probability: NDArray[np.float32]
    net_quantiles_bps: NDArray[np.float32]

    def to_dict(self) -> dict[str, NDArray[np.generic]]:
        return {
            "end_indices": self.end_indices,
            "entry_probability": self.entry_probability,
            "exit_probability": self.exit_probability,
            "net_quantiles_bps": self.net_quantiles_bps,
        }


def _as_float_targets(
    name: str,
    values: np.ndarray | None,
    mask: np.ndarray | None,
    expected_shape: tuple[int, int],
    *,
    binary: bool,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    if values is None:
        if mask is not None:
            raise ValueError(f"{name}_mask requires {name}_targets")
        return (
            np.zeros(expected_shape, dtype=np.float32),
            np.zeros(expected_shape, dtype=bool),
        )
    targets = np.asarray(values, dtype=np.float32)
    if targets.shape != expected_shape:
        raise ValueError(f"{name}_targets must have shape {expected_shape}")
    valid = np.isfinite(targets)
    if mask is None:
        label_mask = valid
    else:
        label_mask = np.asarray(mask, dtype=bool)
        if label_mask.shape != expected_shape:
            raise ValueError(f"{name}_mask must have shape {expected_shape}")
        if bool(np.any(label_mask & ~valid)):
            raise ValueError(f"masked {name} targets must be finite")
    if binary and bool(np.any(label_mask & ((targets < 0.0) | (targets > 1.0)))):
        raise ValueError(f"masked {name} targets must be in [0, 1]")
    return targets, label_mask


class FourHourExtremaSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    """Lazy fixed-window views over a synchronized ten-pair feature panel.

    Only one 60-row window is normalized and copied when ``__getitem__`` is
    called. Targets remain physically separate from model inputs.
    """

    def __init__(
        self,
        features: np.ndarray,
        *,
        end_indices: np.ndarray,
        entry_targets: np.ndarray | None = None,
        exit_targets: np.ndarray | None = None,
        net_targets_bps: np.ndarray | None = None,
        entry_mask: np.ndarray | None = None,
        exit_mask: np.ndarray | None = None,
        quantile_mask: np.ndarray | None = None,
        availability: np.ndarray | None = None,
        scaler: TrainingOnlyRobustScaler | None = None,
        timestamps_ns: np.ndarray | None = None,
        expected_step_ns: int = ONE_MINUTE_NS,
    ) -> None:
        feature_values = np.asarray(features)
        if feature_values.ndim != 3 or feature_values.shape[1:] != (
            PAIR_COUNT,
            FEATURE_COUNT,
        ):
            raise ValueError(f"features must have shape [T, {PAIR_COUNT}, {FEATURE_COUNT}]")
        if feature_values.dtype != np.dtype("float32"):
            raise ValueError("features must use float32 dtype")
        rows = len(feature_values)
        indices = np.asarray(end_indices, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError("end_indices must be one-dimensional")
        if len(indices) and (
            int(indices.min()) < SEQUENCE_LENGTH - 1 or int(indices.max()) >= rows
        ):
            raise IndexError("each end index must address a complete 60-row window")
        if expected_step_ns < 1:
            raise ValueError("expected_step_ns must be positive")

        if availability is None:
            available = None
        else:
            available = np.asarray(availability, dtype=bool)
            if available.shape != (rows, PAIR_COUNT):
                raise ValueError(f"availability must have shape [T, {PAIR_COUNT}]")

        expected_target_shape = (rows, PAIR_COUNT)
        entries, entries_valid = _as_float_targets(
            "entry", entry_targets, entry_mask, expected_target_shape, binary=True
        )
        exits, exits_valid = _as_float_targets(
            "exit", exit_targets, exit_mask, expected_target_shape, binary=True
        )
        net, net_valid = _as_float_targets(
            "net", net_targets_bps, quantile_mask, expected_target_shape, binary=False
        )

        if timestamps_ns is not None:
            timestamps = np.asarray(timestamps_ns, dtype=np.int64)
            if timestamps.shape != (rows,):
                raise ValueError("timestamps_ns must have shape [T]")
            bad_step = np.zeros(rows, dtype=np.int64)
            if rows > 1:
                bad_step[1:] = np.diff(timestamps) != expected_step_ns
            gap_prefix = np.cumsum(bad_step)
            starts = indices - (SEQUENCE_LENGTH - 1)
            if bool(np.any(gap_prefix[indices] - gap_prefix[starts])):
                raise ValueError("a requested sequence crosses a timestamp gap")

        if scaler is not None and scaler.median.shape != (PAIR_COUNT, FEATURE_COUNT):
            raise ValueError("scaler does not match the 10 x 48 feature schema")

        self.features = feature_values
        self.end_indices = indices
        self.entry_targets = entries
        self.exit_targets = exits
        self.net_targets_bps = net
        self.entry_mask = entries_valid
        self.exit_mask = exits_valid
        self.quantile_mask = net_valid
        self.availability = available
        self.scaler = scaler

    def __len__(self) -> int:
        return len(self.end_indices)

    def _available_at_end(self) -> NDArray[np.bool_]:
        if self.availability is None:
            return np.ones((len(self.end_indices), PAIR_COUNT), dtype=bool)
        return np.asarray(self.availability[self.end_indices], dtype=bool)

    def positive_weights(
        self, cap: float = 30.0
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        if cap < 1.0:
            raise ValueError("positive-weight cap must be at least one")
        selected = self.end_indices
        available = self._available_at_end()

        def weights(targets: np.ndarray, mask: np.ndarray) -> NDArray[np.float32]:
            valid = np.asarray(mask[selected], dtype=bool) & available
            positive = np.sum((targets[selected] > 0.5) & valid, axis=0, dtype=np.int64)
            negative = np.sum((targets[selected] <= 0.5) & valid, axis=0, dtype=np.int64)
            ratio = np.divide(
                negative,
                positive,
                out=np.full(PAIR_COUNT, cap, dtype=np.float64),
                where=positive > 0,
            )
            return np.asarray(np.clip(ratio, 1.0, cap), dtype=np.float32)

        return weights(self.entry_targets, self.entry_mask), weights(
            self.exit_targets, self.exit_mask
        )

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        if item < 0:
            item += len(self)
        if not 0 <= item < len(self):
            raise IndexError(item)
        end = int(self.end_indices[item])
        start = end - (SEQUENCE_LENGTH - 1)
        raw = np.asarray(self.features[start : end + 1])
        available_window = (
            None
            if self.availability is None
            else np.asarray(self.availability[start : end + 1], dtype=bool)
        )
        finite_required = np.ones(raw.shape[:-1], dtype=bool)
        if available_window is not None:
            finite_required = available_window
        if bool(np.any(finite_required[..., None] & ~np.isfinite(raw))):
            raise ValueError("available sequence features must be finite")
        if self.scaler is None:
            normalized = np.array(raw, dtype=np.float32, copy=True)
            if available_window is not None:
                normalized[~available_window] = 0.0
        else:
            normalized = self.scaler.transform(raw, availability=available_window)

        available_end = True if self.availability is None else bool(self.availability[end].any())
        pair_available = (
            np.ones(PAIR_COUNT, dtype=bool)
            if self.availability is None
            else np.asarray(self.availability[end], dtype=bool)
        )
        entry_valid = np.asarray(self.entry_mask[end] & pair_available, dtype=bool)
        exit_valid = np.asarray(self.exit_mask[end] & pair_available, dtype=bool)
        quantile_valid = np.asarray(self.quantile_mask[end] & pair_available, dtype=bool)
        if not available_end:
            entry_valid.fill(False)
            exit_valid.fill(False)
            quantile_valid.fill(False)

        entry = np.where(entry_valid, self.entry_targets[end], 0.0).astype(np.float32)
        exit_target = np.where(exit_valid, self.exit_targets[end], 0.0).astype(np.float32)
        net = np.where(quantile_valid, self.net_targets_bps[end], 0.0).astype(np.float32)
        return {
            "features": torch.from_numpy(normalized),
            "entry_target": torch.from_numpy(entry),
            "exit_target": torch.from_numpy(exit_target),
            "net_target_bps": torch.from_numpy(net),
            "entry_mask": torch.from_numpy(entry_valid),
            "exit_mask": torch.from_numpy(exit_valid),
            "quantile_mask": torch.from_numpy(quantile_valid),
            "end_index": torch.tensor(end, dtype=torch.int64),
        }


class FourHourExtremaLSTM(nn.Module):
    """Compact causal LSTM over one synchronized ten-market sequence."""

    def __init__(self, config: FourHourExtremaLSTMConfig | None = None) -> None:
        super().__init__()
        self.config = config or FourHourExtremaLSTMConfig()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            self.pair_projection = nn.Linear(
                self.config.feature_count, self.config.pair_projection_size
            )
            self.pair_norm = nn.LayerNorm(self.config.pair_projection_size)
            self.input_projection = nn.Sequential(
                nn.Linear(
                    self.config.pair_count * self.config.pair_projection_size,
                    self.config.input_projection_size,
                ),
                nn.LayerNorm(self.config.input_projection_size),
                nn.GELU(),
                nn.Dropout(self.config.dropout),
            )
            self.lstm = nn.LSTM(
                self.config.input_projection_size,
                self.config.hidden_size,
                num_layers=self.config.recurrent_layers,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(self.config.hidden_size, self.config.head_size),
                nn.LayerNorm(self.config.head_size),
                nn.GELU(),
                nn.Dropout(self.config.dropout),
            )
            self.entry_head = nn.Linear(self.config.head_size, self.config.pair_count)
            self.exit_head = nn.Linear(self.config.head_size, self.config.pair_count)
            self.quantile_head = nn.Linear(
                self.config.head_size,
                self.config.pair_count * len(QUANTILE_LEVELS),
            )
            self._initialize_quantile_head()

    def _initialize_quantile_head(self) -> None:
        nn.init.xavier_uniform_(self.quantile_head.weight, gain=0.25)
        bias = self.quantile_head.bias.view(PAIR_COUNT, len(QUANTILE_LEVELS))
        with torch.no_grad():
            bias[:, 0].fill_(-0.5)
            bias[:, 1:].fill_(-2.5)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 4 or tuple(features.shape[1:]) != (
            SEQUENCE_LENGTH,
            PAIR_COUNT,
            FEATURE_COUNT,
        ):
            raise ValueError(
                f"features must have shape [batch, {SEQUENCE_LENGTH}, "
                f"{PAIR_COUNT}, {FEATURE_COUNT}]"
            )
        batch, time, _, _ = features.shape
        pair_tokens = F.gelu(self.pair_norm(self.pair_projection(features)))
        synchronized = self.input_projection(pair_tokens.reshape(batch, time, -1))
        temporal, _ = self.lstm(synchronized)
        representation = self.head(temporal[:, -1])
        raw_quantiles = self.quantile_head(representation).reshape(
            batch, PAIR_COUNT, len(QUANTILE_LEVELS)
        )
        base = raw_quantiles[..., :1]
        increments = F.softplus(raw_quantiles[..., 1:])
        quantiles = torch.cat((base, base + torch.cumsum(increments, dim=-1)), dim=-1)
        return {
            "entry_logits": self.entry_head(representation),
            "exit_logits": self.exit_head(representation),
            "net_quantiles": quantiles,
        }

    def metadata(self) -> dict[str, object]:
        return {
            "model_family": "four_hour_extrema_shared_ten_pair_lstm",
            "config": asdict(self.config),
            "sequence_length": SEQUENCE_LENGTH,
            "quantile_levels": list(QUANTILE_LEVELS),
            "target_scale_bps": TARGET_SCALE_BPS,
            "input_layout": "[batch, 60, 10, 48]",
        }


def _validate_loss_tensor(
    name: str,
    target: torch.Tensor,
    mask: torch.Tensor,
    expected_shape: torch.Size,
    *,
    binary: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if target.shape != expected_shape or mask.shape != expected_shape:
        raise ValueError(f"{name} target/mask do not match model outputs")
    valid = mask.to(dtype=torch.bool)
    if bool((valid & ~torch.isfinite(target)).any()):
        raise ValueError(f"valid {name} targets must be finite")
    if binary and bool((valid & ((target < 0.0) | (target > 1.0))).any()):
        raise ValueError(f"valid {name} targets must be in [0, 1]")
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    return safe_target, valid


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if bool(mask.any()):
        return values[mask].mean()
    return values.sum() * 0.0


def four_hour_extrema_loss(
    outputs: dict[str, torch.Tensor],
    entry_targets: torch.Tensor,
    exit_targets: torch.Tensor,
    net_targets_bps: torch.Tensor,
    entry_mask: torch.Tensor,
    exit_mask: torch.Tensor,
    quantile_mask: torch.Tensor,
    *,
    config: FourHourExtremaLossConfig | None = None,
    entry_positive_weight: torch.Tensor | None = None,
    exit_positive_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    loss_config = config or FourHourExtremaLossConfig()
    required = {"entry_logits", "exit_logits", "net_quantiles"}
    if set(outputs) != required:
        raise ValueError(f"outputs must contain exactly {sorted(required)}")
    entry_logits = outputs["entry_logits"]
    exit_logits = outputs["exit_logits"]
    quantiles = outputs["net_quantiles"]
    if entry_logits.ndim != 2 or entry_logits.shape[1] != PAIR_COUNT:
        raise ValueError("entry logits must have shape [batch, 10]")
    if exit_logits.shape != entry_logits.shape:
        raise ValueError("exit logits must match entry logits")
    if quantiles.shape != (*entry_logits.shape, len(QUANTILE_LEVELS)):
        raise ValueError("net quantiles must have shape [batch, 10, 3]")

    entry_target, valid_entry = _validate_loss_tensor(
        "entry", entry_targets, entry_mask, entry_logits.shape, binary=True
    )
    exit_target, valid_exit = _validate_loss_tensor(
        "exit", exit_targets, exit_mask, exit_logits.shape, binary=True
    )
    net_target, valid_quantile = _validate_loss_tensor(
        "net", net_targets_bps, quantile_mask, entry_logits.shape, binary=False
    )
    if not bool(valid_entry.any() or valid_exit.any() or valid_quantile.any()):
        raise ValueError("loss batch contains no valid labels")

    entry_raw = F.binary_cross_entropy_with_logits(
        entry_logits,
        entry_target.to(entry_logits.dtype),
        reduction="none",
        pos_weight=entry_positive_weight,
    )
    exit_raw = F.binary_cross_entropy_with_logits(
        exit_logits,
        exit_target.to(exit_logits.dtype),
        reduction="none",
        pos_weight=exit_positive_weight,
    )
    entry_bce = _masked_mean(entry_raw, valid_entry)
    exit_bce = _masked_mean(exit_raw, valid_exit)

    clipped_target = (
        net_target.clamp(-loss_config.target_clip_bps, loss_config.target_clip_bps)
        / TARGET_SCALE_BPS
    )
    levels = torch.tensor(QUANTILE_LEVELS, dtype=quantiles.dtype, device=quantiles.device)
    error = clipped_target[..., None].to(quantiles.dtype) - quantiles
    pinball_raw = torch.maximum(levels * error, (levels - 1.0) * error)
    expanded_quantile_mask = valid_quantile[..., None].expand_as(pinball_raw)
    pinball = _masked_mean(pinball_raw, expanded_quantile_mask)

    total = (
        loss_config.entry_weight * entry_bce
        + loss_config.exit_weight * exit_bce
        + loss_config.quantile_weight * pinball
    )
    return total, {
        "total": float(total.detach()),
        "entry_bce": float(entry_bce.detach()),
        "exit_bce": float(exit_bce.detach()),
        "quantile_pinball": float(pinball.detach()),
        "entry_labels": float(valid_entry.sum().detach()),
        "exit_labels": float(valid_exit.sum().detach()),
        "quantile_labels": float(valid_quantile.sum().detach()),
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _deterministic_training_positions(rows: int, maximum: int | None) -> NDArray[np.int64]:
    if maximum is None or rows <= maximum:
        return np.arange(rows, dtype=np.int64)
    return np.linspace(0, rows - 1, num=maximum, dtype=np.int64)


def _move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


def train_four_hour_extrema_model(
    model: FourHourExtremaLSTM,
    dataset: FourHourExtremaSequenceDataset,
    *,
    config: FourHourExtremaTrainingConfig | None = None,
    loss_config: FourHourExtremaLossConfig | None = None,
    device: str | torch.device = "cpu",
) -> tuple[FourHourExtremaEpochMetrics, ...]:
    training_config = config or FourHourExtremaTrainingConfig()
    objective_config = loss_config or FourHourExtremaLossConfig()
    if len(dataset) < 1:
        raise ValueError("training dataset cannot be empty")
    seed_everything(training_config.seed)
    torch.set_num_threads(training_config.torch_threads)
    target_device = torch.device(device)
    model.to(target_device)

    positions = _deterministic_training_positions(
        len(dataset), training_config.maximum_training_rows
    )
    source: Dataset[dict[str, torch.Tensor]] = (
        dataset
        if len(positions) == len(dataset)
        else Subset(dataset, positions.tolist())
    )
    generator = torch.Generator()
    generator.manual_seed(training_config.seed)
    loader = DataLoader(
        source,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    entry_weight_values, exit_weight_values = dataset.positive_weights(
        training_config.positive_weight_cap
    )
    entry_positive_weight = torch.from_numpy(entry_weight_values).to(target_device)
    exit_positive_weight = torch.from_numpy(exit_weight_values).to(target_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )

    history: list[FourHourExtremaEpochMetrics] = []
    for epoch in range(1, training_config.epochs + 1):
        model.train()
        sums = {
            "total": 0.0,
            "entry_bce": 0.0,
            "exit_bce": 0.0,
            "quantile_pinball": 0.0,
        }
        sample_count = 0
        batch_count = 0
        for raw_batch in loader:
            batch = _move_batch(raw_batch, target_device)
            if not bool(
                batch["entry_mask"].any()
                or batch["exit_mask"].any()
                or batch["quantile_mask"].any()
            ):
                continue
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["features"])
            loss, parts = four_hour_extrema_loss(
                outputs,
                batch["entry_target"],
                batch["exit_target"],
                batch["net_target_bps"],
                batch["entry_mask"],
                batch["exit_mask"],
                batch["quantile_mask"],
                config=objective_config,
                entry_positive_weight=entry_positive_weight,
                exit_positive_weight=exit_positive_weight,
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

            current_batch_size = len(batch["features"])
            for name in sums:
                sums[name] += parts[name] * current_batch_size
            sample_count += current_batch_size
            batch_count += 1
        if sample_count < 1:
            raise ValueError("training dataset contains no valid labels")
        history.append(
            FourHourExtremaEpochMetrics(
                epoch=epoch,
                total=sums["total"] / sample_count,
                entry_bce=sums["entry_bce"] / sample_count,
                exit_bce=sums["exit_bce"] / sample_count,
                quantile_pinball=sums["quantile_pinball"] / sample_count,
                samples=sample_count,
                batches=batch_count,
            )
        )
    return tuple(history)


def predict_four_hour_extrema(
    model: FourHourExtremaLSTM,
    dataset: FourHourExtremaSequenceDataset,
    *,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> FourHourExtremaPredictions:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    target_device = torch.device(device)
    model.to(target_device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    end_indices: list[NDArray[np.int64]] = []
    entry_probabilities: list[NDArray[np.float32]] = []
    exit_probabilities: list[NDArray[np.float32]] = []
    quantile_predictions: list[NDArray[np.float32]] = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for raw_batch in loader:
            batch = _move_batch(raw_batch, target_device)
            outputs = model(batch["features"])
            end_indices.append(batch["end_index"].detach().cpu().numpy().astype("int64"))
            entry_probabilities.append(
                torch.sigmoid(outputs["entry_logits"])
                .detach()
                .cpu()
                .numpy()
                .astype("float32")
            )
            exit_probabilities.append(
                torch.sigmoid(outputs["exit_logits"])
                .detach()
                .cpu()
                .numpy()
                .astype("float32")
            )
            quantile_predictions.append(
                (
                    outputs["net_quantiles"].detach().cpu().numpy() * TARGET_SCALE_BPS
                ).astype("float32")
            )
    if was_training:
        model.train()
    if not end_indices:
        return FourHourExtremaPredictions(
            end_indices=np.empty(0, dtype=np.int64),
            entry_probability=np.empty((0, PAIR_COUNT), dtype=np.float32),
            exit_probability=np.empty((0, PAIR_COUNT), dtype=np.float32),
            net_quantiles_bps=np.empty(
                (0, PAIR_COUNT, len(QUANTILE_LEVELS)), dtype=np.float32
            ),
        )
    return FourHourExtremaPredictions(
        end_indices=np.concatenate(end_indices),
        entry_probability=np.concatenate(entry_probabilities),
        exit_probability=np.concatenate(exit_probabilities),
        net_quantiles_bps=np.concatenate(quantile_predictions),
    )

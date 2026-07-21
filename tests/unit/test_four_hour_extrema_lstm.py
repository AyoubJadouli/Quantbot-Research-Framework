from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from quantbot.ml.four_hour_extrema_lstm import (
    FEATURE_COUNT,
    HEAD_SIZE,
    INPUT_PROJECTION_SIZE,
    LSTM_HIDDEN_SIZE,
    PAIR_COUNT,
    PAIR_PROJECTION_SIZE,
    QUANTILE_LEVELS,
    SEQUENCE_LENGTH,
    FourHourExtremaLossConfig,
    FourHourExtremaLSTM,
    FourHourExtremaLSTMConfig,
    FourHourExtremaSequenceDataset,
    FourHourExtremaTrainingConfig,
    TrainingOnlyRobustScaler,
    four_hour_extrema_loss,
    predict_four_hour_extrema,
    train_four_hour_extrema_model,
)


def _panel(rows: int = 66) -> np.ndarray:
    generator = np.random.default_rng(20260704)
    return generator.normal(size=(rows, PAIR_COUNT, FEATURE_COUNT)).astype("float32")


def _targets(rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    entry = np.zeros((rows, PAIR_COUNT), dtype="float32")
    exit_target = np.zeros_like(entry)
    net = np.full_like(entry, -21.0)
    for row in range(SEQUENCE_LENGTH - 1, rows):
        entry[row, row % PAIR_COUNT] = 1.0
        exit_target[row, (row + 2) % PAIR_COUNT] = 1.0
        net[row] = np.linspace(-40.0, 80.0, PAIR_COUNT, dtype="float32")
    return entry, exit_target, net


def _dataset(rows: int = 66) -> FourHourExtremaSequenceDataset:
    features = _panel(rows)
    entry, exit_target, net = _targets(rows)
    scaler = TrainingOnlyRobustScaler.fit(features, np.arange(rows, dtype="int64"))
    return FourHourExtremaSequenceDataset(
        features,
        end_indices=np.arange(SEQUENCE_LENGTH - 1, rows, dtype="int64"),
        entry_targets=entry,
        exit_targets=exit_target,
        net_targets_bps=net,
        scaler=scaler,
    )


def test_training_only_scaler_and_lazy_sequence_are_future_invariant() -> None:
    features = _panel(65)
    train_indices = np.arange(60, dtype="int64")
    first = TrainingOnlyRobustScaler.fit(features, train_indices)
    future_changed = features.copy()
    future_changed[60:] = 1_000_000.0
    second = TrainingOnlyRobustScaler.fit(future_changed, train_indices)
    np.testing.assert_array_equal(first.median, second.median)
    np.testing.assert_array_equal(first.scale, second.scale)

    entry, exit_target, net = _targets(len(features))
    dataset = FourHourExtremaSequenceDataset(
        features,
        end_indices=np.array([59], dtype="int64"),
        entry_targets=entry,
        exit_targets=exit_target,
        net_targets_bps=net,
        scaler=first,
    )
    features[59, 0, 0] = first.median[0, 0] + 2.0 * first.scale[0, 0]
    sample = dataset[0]
    assert sample["features"].shape == (SEQUENCE_LENGTH, PAIR_COUNT, FEATURE_COUNT)
    assert float(sample["features"][-1, 0, 0]) == pytest.approx(2.0)
    assert int(sample["end_index"]) == 59


def test_dataset_masks_unavailable_pairs_and_rejects_gaps() -> None:
    rows = 62
    features = _panel(rows)
    entry, exit_target, net = _targets(rows)
    availability = np.ones((rows, PAIR_COUNT), dtype=bool)
    availability[58:60, 3] = False
    features[58, 3] = np.nan
    dataset = FourHourExtremaSequenceDataset(
        features,
        end_indices=np.array([59], dtype="int64"),
        entry_targets=entry,
        exit_targets=exit_target,
        net_targets_bps=net,
        availability=availability,
    )
    sample = dataset[0]
    assert not bool(sample["entry_mask"][3])
    assert not bool(sample["exit_mask"][3])
    assert not bool(sample["quantile_mask"][3])
    assert torch.count_nonzero(sample["features"][-2, 3]) == 0

    timestamps = np.arange(rows, dtype="int64") * 60_000_000_000
    timestamps[30:] += 60_000_000_000
    with pytest.raises(ValueError, match="timestamp gap"):
        FourHourExtremaSequenceDataset(
            _panel(rows),
            end_indices=np.array([59], dtype="int64"),
            timestamps_ns=timestamps,
        )


def test_dataset_requires_finite_available_features() -> None:
    features = _panel(60)
    features[10, 1, 2] = np.nan
    dataset = FourHourExtremaSequenceDataset(
        features,
        end_indices=np.array([59], dtype="int64"),
    )
    with pytest.raises(ValueError, match="must be finite"):
        dataset[0]


def test_model_has_frozen_factorized_architecture_and_monotone_outputs() -> None:
    config = FourHourExtremaLSTMConfig(dropout=0.0)
    first = FourHourExtremaLSTM(config).eval()
    second = FourHourExtremaLSTM(config).eval()
    assert first.pair_projection.in_features == FEATURE_COUNT
    assert first.pair_projection.out_features == PAIR_PROJECTION_SIZE
    input_layer = first.input_projection[0]
    assert isinstance(input_layer, nn.Linear)
    assert input_layer.in_features == PAIR_COUNT * PAIR_PROJECTION_SIZE
    assert input_layer.out_features == INPUT_PROJECTION_SIZE
    assert first.lstm.input_size == INPUT_PROJECTION_SIZE
    assert first.lstm.hidden_size == LSTM_HIDDEN_SIZE
    assert first.lstm.num_layers == 1
    head_layer = first.head[0]
    assert isinstance(head_layer, nn.Linear)
    assert head_layer.out_features == HEAD_SIZE

    features = torch.randn(2, SEQUENCE_LENGTH, PAIR_COUNT, FEATURE_COUNT)
    with torch.no_grad():
        first_outputs = first(features)
        second_outputs = second(features)
    assert first_outputs["entry_logits"].shape == (2, PAIR_COUNT)
    assert first_outputs["exit_logits"].shape == (2, PAIR_COUNT)
    assert first_outputs["net_quantiles"].shape == (
        2,
        PAIR_COUNT,
        len(QUANTILE_LEVELS),
    )
    assert torch.all(
        first_outputs["net_quantiles"][..., 1:]
        >= first_outputs["net_quantiles"][..., :-1]
    )
    for name in first_outputs:
        torch.testing.assert_close(first_outputs[name], second_outputs[name], rtol=0.0, atol=0.0)

    with pytest.raises(ValueError, match="features must have shape"):
        first(torch.zeros(1, 59, PAIR_COUNT, FEATURE_COUNT))
    with pytest.raises(ValueError, match="architecture is frozen"):
        FourHourExtremaLSTMConfig(hidden_size=64)


def test_masked_bce_and_pinball_loss_is_finite_and_backpropagates() -> None:
    model = FourHourExtremaLSTM(FourHourExtremaLSTMConfig(dropout=0.0))
    outputs = model(torch.randn(2, SEQUENCE_LENGTH, PAIR_COUNT, FEATURE_COUNT))
    entry = torch.zeros(2, PAIR_COUNT)
    exit_target = torch.zeros_like(entry)
    net = torch.linspace(-100.0, 100.0, steps=2 * PAIR_COUNT).reshape(2, PAIR_COUNT)
    entry[0, 1] = 1.0
    exit_target[1, 2] = 1.0
    entry_mask = torch.ones_like(entry, dtype=torch.bool)
    exit_mask = torch.ones_like(entry, dtype=torch.bool)
    quantile_mask = torch.ones_like(entry, dtype=torch.bool)
    entry_mask[1, 9] = False
    entry[1, 9] = torch.nan
    total, parts = four_hour_extrema_loss(
        outputs,
        entry,
        exit_target,
        net,
        entry_mask,
        exit_mask,
        quantile_mask,
        config=FourHourExtremaLossConfig(),
        entry_positive_weight=torch.ones(PAIR_COUNT),
        exit_positive_weight=torch.ones(PAIR_COUNT),
    )
    assert torch.isfinite(total)
    assert parts["entry_labels"] == 19.0
    assert parts["exit_labels"] == 20.0
    assert parts["quantile_labels"] == 20.0
    total.backward()  # type: ignore[no-untyped-call]
    assert model.entry_head.weight.grad is not None
    assert model.exit_head.weight.grad is not None
    assert model.quantile_head.weight.grad is not None

    empty = torch.zeros_like(entry, dtype=torch.bool)
    with pytest.raises(ValueError, match="no valid labels"):
        four_hour_extrema_loss(
            outputs,
            torch.zeros_like(entry),
            torch.zeros_like(entry),
            torch.zeros_like(entry),
            empty,
            empty,
            empty,
        )


def test_training_and_prediction_helpers_are_deterministic() -> None:
    dataset = _dataset(65)
    config = FourHourExtremaTrainingConfig(
        epochs=1,
        batch_size=2,
        maximum_training_rows=5,
        torch_threads=1,
    )
    first = FourHourExtremaLSTM(FourHourExtremaLSTMConfig(dropout=0.10))
    second = FourHourExtremaLSTM(FourHourExtremaLSTMConfig(dropout=0.10))
    first_history = train_four_hour_extrema_model(first, dataset, config=config)
    second_history = train_four_hour_extrema_model(second, dataset, config=config)
    assert first_history == second_history
    assert first_history[0].samples == 5
    assert first_history[0].batches == 3
    for name, first_value in first.state_dict().items():
        torch.testing.assert_close(first_value, second.state_dict()[name], rtol=0.0, atol=0.0)

    first.train()
    predictions = predict_four_hour_extrema(first, dataset, batch_size=3)
    assert first.training
    np.testing.assert_array_equal(predictions.end_indices, dataset.end_indices)
    assert predictions.entry_probability.shape == (len(dataset), PAIR_COUNT)
    assert predictions.exit_probability.shape == (len(dataset), PAIR_COUNT)
    assert predictions.net_quantiles_bps.shape == (
        len(dataset),
        PAIR_COUNT,
        len(QUANTILE_LEVELS),
    )
    assert np.all((predictions.entry_probability >= 0.0) & (predictions.entry_probability <= 1.0))
    assert np.all((predictions.exit_probability >= 0.0) & (predictions.exit_probability <= 1.0))
    assert np.all(np.diff(predictions.net_quantiles_bps, axis=-1) >= 0.0)


def test_empty_inference_dataset_has_schema_stable_predictions() -> None:
    dataset = FourHourExtremaSequenceDataset(
        _panel(60),
        end_indices=np.empty(0, dtype="int64"),
    )
    predictions = predict_four_hour_extrema(
        FourHourExtremaLSTM(FourHourExtremaLSTMConfig(dropout=0.0)), dataset
    )
    assert predictions.end_indices.shape == (0,)
    assert predictions.entry_probability.shape == (0, PAIR_COUNT)
    assert predictions.net_quantiles_bps.shape == (0, PAIR_COUNT, len(QUANTILE_LEVELS))

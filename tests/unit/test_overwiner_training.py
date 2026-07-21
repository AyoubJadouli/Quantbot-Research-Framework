from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from quantbot.ml.overwiner import TrainOnlyRobustScaler
from quantbot.ml.overwiner_model import (
    OverWinerLossConfig,
    OverWinerModelConfig,
    OverWinerSequenceModel,
)
from quantbot.ml.overwiner_training import (
    StatefulTrainingConfig,
    build_optimizer,
    evaluate_stateful_loss,
    predict_statefully,
    quantile_coverage_metrics,
    recurrent_state_to_cpu,
    state_dict_to_cpu,
    train_stateful_epoch,
)


def _arrays(rows: int = 12) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(rows, 10, 44)).astype("float32")
    availability = np.ones((rows, 10), dtype=bool)
    terminal = rng.normal(0.0, 30.0, size=(rows, 10, 4)).astype("float32")
    labels = np.ones((rows, 10), dtype=bool)
    return features, availability, terminal, labels


@pytest.mark.parametrize("architecture", ["gru", "hybrid_parallel", "gru_lstm", "lstm_gru"])
def test_stateful_train_evaluate_and_predict_contract(architecture: str) -> None:
    features, availability, terminal, labels = _arrays()
    scaler = TrainOnlyRobustScaler.fit(features, np.arange(8), availability=availability)
    model = OverWinerSequenceModel(
        OverWinerModelConfig(
            architecture=architecture,  # type: ignore[arg-type]
            pair_embedding_size=4,
            hidden_size=8,
            head_size=12,
        )
    )
    training = StatefulTrainingConfig(chunk_length=4)
    optimizer = build_optimizer(model, training)
    loss = OverWinerLossConfig()

    trained = train_stateful_epoch(
        model,
        optimizer,
        features=features,
        availability=availability,
        terminal_net_bps=terminal,
        label_mask=labels,
        scaler=scaler,
        start=0,
        stop=8,
        training_config=training,
        loss_config=loss,
        device=torch.device("cpu"),
    )
    evaluated = evaluate_stateful_loss(
        model,
        features=features,
        availability=availability,
        terminal_net_bps=terminal,
        label_mask=labels,
        scaler=scaler,
        context_start=0,
        evaluation_start=8,
        evaluation_stop=12,
        chunk_length=4,
        loss_config=loss,
        device=torch.device("cpu"),
    )
    predictions = predict_statefully(
        model,
        features=features,
        availability=availability,
        scaler=scaler,
        context_start=0,
        prediction_start=8,
        prediction_stop=12,
        chunk_length=4,
        device=torch.device("cpu"),
    )

    assert trained.valid_pair_rows == 80
    assert evaluated.valid_pair_rows == 40
    assert predictions["mean_net_bps"].shape == (4, 10, 4)
    assert predictions["net_quantiles_bps"].shape == (4, 10, 4, 7)


def _nested_state_tensors(state: object) -> list[torch.Tensor]:
    if isinstance(state, torch.Tensor):
        return [state]
    if isinstance(state, tuple):
        tensors: list[torch.Tensor] = []
        for value in state:
            tensors.extend(_nested_state_tensors(value))
        return tensors
    return []


@pytest.mark.parametrize("architecture", ["hybrid_parallel", "gru_lstm", "lstm_gru"])
def test_hybrid_checkpoint_round_trip_preserves_nested_state_and_outputs(
    architecture: str, tmp_path: Path
) -> None:
    config = OverWinerModelConfig(
        architecture=architecture,  # type: ignore[arg-type]
        pair_embedding_size=4,
        hidden_size=8,
        head_size=12,
        dropout=0.0,
        seed=42,
    )
    model = OverWinerSequenceModel(config).eval()
    first = torch.randn(1, 5, 10, 44)
    continuation = torch.randn(1, 3, 10, 44)
    with torch.no_grad():
        _, state = model(first)
        expected, _ = model(continuation, state)
    persisted_state = recurrent_state_to_cpu(state)
    checkpoint = tmp_path / f"{architecture}.pt"
    torch.save(
        {
            "model_state_dict": state_dict_to_cpu(model),
            "recurrent_state": persisted_state,
        },
        checkpoint,
    )

    restored_payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored = OverWinerSequenceModel(config).eval()
    restored.load_state_dict(restored_payload["model_state_dict"], strict=True)
    with torch.no_grad():
        actual, _ = restored(continuation, restored_payload["recurrent_state"])

    assert len(_nested_state_tensors(persisted_state)) == 3
    assert all(tensor.device.type == "cpu" for tensor in _nested_state_tensors(persisted_state))
    for name in expected:
        torch.testing.assert_close(expected[name], actual[name])


def test_quantile_coverage_metrics_report_ordered_levels() -> None:
    realized = np.zeros((2, 10, 4), dtype="float32")
    quantiles = np.zeros((2, 10, 4, 7), dtype="float32")
    quantiles[..., 0] = -1.0
    quantiles[..., 1:] = 1.0
    metrics = quantile_coverage_metrics(quantiles, realized, np.ones((2, 10, 4), dtype=bool))

    assert metrics["coverage_q05"] == 0.0
    assert metrics["coverage_q10"] == 1.0
    assert metrics["maximum_absolute_coverage_error"] > 0.0


def test_training_rejects_nonfinite_available_inputs_and_empty_labels() -> None:
    features, availability, terminal, labels = _arrays()
    scaler = TrainOnlyRobustScaler.fit(features, np.arange(8), availability=availability)
    model = OverWinerSequenceModel(
        OverWinerModelConfig(pair_embedding_size=4, hidden_size=8, head_size=12)
    )
    training = StatefulTrainingConfig(chunk_length=4)
    optimizer = build_optimizer(model, training)
    features[0, 0, 0] = np.nan
    with np.testing.assert_raises_regex(ValueError, "features must be finite"):
        train_stateful_epoch(
            model,
            optimizer,
            features=features,
            availability=availability,
            terminal_net_bps=terminal,
            label_mask=labels,
            scaler=scaler,
            start=0,
            stop=8,
            training_config=training,
            loss_config=OverWinerLossConfig(),
            device=torch.device("cpu"),
        )

    features[0, 0, 0] = 0.0
    labels[:] = False
    with np.testing.assert_raises_regex(ValueError, "no valid labeled"):
        train_stateful_epoch(
            model,
            optimizer,
            features=features,
            availability=availability,
            terminal_net_bps=terminal,
            label_mask=labels,
            scaler=scaler,
            start=0,
            stop=8,
            training_config=training,
            loss_config=OverWinerLossConfig(),
            device=torch.device("cpu"),
        )

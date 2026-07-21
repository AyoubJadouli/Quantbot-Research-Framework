from __future__ import annotations

import numpy as np
import pytest
import torch

from quantbot.ml.overwiner_model import (
    EXIT_HORIZONS_MINUTES,
    QUANTILE_LEVELS,
    SUPPORTED_ARCHITECTURES,
    OverWinerModelConfig,
    OverWinerSequenceModel,
    compute_positive_weights,
    distributional_loss,
    outputs_to_numpy,
)


def _state_tensors(state: object) -> list[torch.Tensor]:
    if isinstance(state, torch.Tensor):
        return [state]
    if isinstance(state, tuple):
        tensors: list[torch.Tensor] = []
        for value in state:
            tensors.extend(_state_tensors(value))
        return tensors
    return []


@pytest.mark.parametrize("architecture", SUPPORTED_ARCHITECTURES)
def test_sequence_model_output_contract_and_state(architecture: str) -> None:
    config = OverWinerModelConfig(
        architecture=architecture,  # type: ignore[arg-type]
        pair_embedding_size=4,
        hidden_size=12,
        head_size=16,
    )
    model = OverWinerSequenceModel(config)
    outputs, state = model(torch.randn(2, 7, 10, 44))

    assert outputs["mean_net"].shape == (2, 7, 10, len(EXIT_HORIZONS_MINUTES))
    assert outputs["net_quantiles"].shape == (
        2,
        7,
        10,
        len(EXIT_HORIZONS_MINUTES),
        len(QUANTILE_LEVELS),
    )
    assert torch.all(torch.diff(outputs["net_quantiles"], dim=-1) >= 0.0)
    assert state is not None
    detached = model.detach_state(state)
    state_tensors = _state_tensors(detached)
    assert len(state_tensors) == (
        1 if architecture == "gru" else 2 if architecture == "lstm" else 3
    )
    assert all(not value.requires_grad for value in state_tensors)


def test_distributional_loss_is_finite_and_backpropagates() -> None:
    model = OverWinerSequenceModel(
        OverWinerModelConfig(pair_embedding_size=4, hidden_size=12, head_size=16)
    )
    outputs, _ = model(torch.randn(1, 5, 10, 44))
    target = torch.randn(1, 5, 10, 4) * 50.0
    valid = torch.ones(1, 5, 10, dtype=torch.bool)

    loss, parts = distributional_loss(outputs, target, valid)
    loss.backward()  # type: ignore[no-untyped-call]

    assert torch.isfinite(loss)
    assert set(parts) == {"total", "mean", "quantile", "positive_bce", "goal30_bce"}
    assert model.mean_head.weight.grad is not None


@pytest.mark.parametrize("architecture", ["hybrid_parallel", "gru_lstm", "lstm_gru"])
def test_hybrid_branches_and_fusion_receive_gradients(architecture: str) -> None:
    model = OverWinerSequenceModel(
        OverWinerModelConfig(
            architecture=architecture,  # type: ignore[arg-type]
            pair_embedding_size=4,
            hidden_size=12,
            head_size=16,
            dropout=0.0,
        )
    )
    outputs, _ = model(torch.randn(1, 4, 10, 44))

    outputs["mean_net"].sum().backward()

    assert model.gru_recurrent is not None
    assert model.lstm_recurrent is not None
    assert model.gru_recurrent.weight_ih_l0.grad is not None
    assert model.lstm_recurrent.weight_ih_l0.grad is not None
    fusion = model.hybrid_gate if architecture == "hybrid_parallel" else model.hybrid_norm
    assert fusion is not None
    assert fusion.weight.grad is not None


def test_loss_rejects_empty_mask() -> None:
    model = OverWinerSequenceModel(
        OverWinerModelConfig(pair_embedding_size=4, hidden_size=12, head_size=16)
    )
    outputs, _ = model(torch.randn(1, 2, 10, 44))
    with pytest.raises(ValueError, match="no valid rows"):
        distributional_loss(
            outputs,
            torch.zeros(1, 2, 10, 4),
            torch.zeros(1, 2, 10, dtype=torch.bool),
        )


def test_positive_weights_use_training_rows_only() -> None:
    targets = np.full((4, 10, 4), -10.0, dtype="float32")
    targets[0, :, :] = 20.0
    targets[2:, :, :] = 1000.0
    weights = compute_positive_weights(
        targets, np.array([True, True, False, False]), threshold_bps=0.0
    )
    repeated = targets.copy()
    repeated[2:] = -1000.0

    np.testing.assert_array_equal(
        weights,
        compute_positive_weights(repeated, np.array([True, True, False, False]), threshold_bps=0.0),
    )
    assert np.all(weights == pytest.approx(1.0))


def test_numpy_outputs_are_in_bps_and_probabilities() -> None:
    model = OverWinerSequenceModel(
        OverWinerModelConfig(pair_embedding_size=4, hidden_size=12, head_size=16)
    )
    outputs, _ = model(torch.zeros(1, 1, 10, 44))
    converted = outputs_to_numpy(outputs)

    assert converted["mean_net_bps"].shape == (1, 1, 10, 4)
    assert converted["net_quantiles_bps"].shape == (1, 1, 10, 4, 7)
    assert np.all((converted["p_positive"] >= 0.0) & (converted["p_positive"] <= 1.0))
    assert np.all(converted["p_net_ge_30"] <= converted["p_positive"])


@pytest.mark.parametrize("architecture", SUPPORTED_ARCHITECTURES)
def test_future_feature_changes_cannot_change_earlier_predictions(
    architecture: str,
) -> None:
    model = OverWinerSequenceModel(
        OverWinerModelConfig(
            architecture=architecture,  # type: ignore[arg-type]
            pair_embedding_size=4,
            hidden_size=12,
            head_size=16,
            dropout=0.0,
        )
    ).eval()
    original = torch.randn(1, 12, 10, 44)
    changed = original.clone()
    changed[:, 7:] = torch.randn_like(changed[:, 7:]) * 100.0

    with torch.no_grad():
        first, _ = model(original)
        second, _ = model(changed)

    for name in first:
        torch.testing.assert_close(first[name][:, :7], second[name][:, :7])


@pytest.mark.parametrize("architecture", SUPPORTED_ARCHITECTURES)
def test_carried_chunk_state_matches_one_pass_inference(architecture: str) -> None:
    model = OverWinerSequenceModel(
        OverWinerModelConfig(
            architecture=architecture,  # type: ignore[arg-type]
            pair_embedding_size=4,
            hidden_size=12,
            head_size=16,
            dropout=0.0,
        )
    ).eval()
    features = torch.randn(1, 11, 10, 44)
    with torch.no_grad():
        complete, _ = model(features)
        state = None
        pieces: dict[str, list[torch.Tensor]] = {name: [] for name in complete}
        for chunk in (features[:, :3], features[:, 3:8], features[:, 8:]):
            outputs, state = model(chunk, state)
            state = model.detach_state(state)
            for name, values in outputs.items():
                pieces[name].append(values)

    for name, values in complete.items():
        torch.testing.assert_close(values, torch.cat(pieces[name], dim=1))


@pytest.mark.parametrize("architecture", SUPPORTED_ARCHITECTURES)
def test_explicit_zero_state_matches_implicit_recurrent_state(architecture: str) -> None:
    model = OverWinerSequenceModel(
        OverWinerModelConfig(
            architecture=architecture,  # type: ignore[arg-type]
            pair_embedding_size=4,
            hidden_size=12,
            head_size=16,
            dropout=0.0,
        )
    ).eval()
    features = torch.randn(2, 5, 10, 44)

    with torch.no_grad():
        implicit, _ = model(features)
        explicit, state = model(
            features, model.initial_state(batch_size=2, device=torch.device("cpu"))
        )

    assert state is not None
    for name in implicit:
        torch.testing.assert_close(implicit[name], explicit[name])


def test_hybrid_parameter_counts_remain_cpu_practical_and_legacy_keys_stay_stable() -> None:
    configs = {
        architecture: OverWinerModelConfig(
            architecture=architecture,
            pair_embedding_size=4,
            hidden_size=12,
            head_size=16,
            dropout=0.0,
        )
        for architecture in SUPPORTED_ARCHITECTURES
    }
    models = {
        architecture: OverWinerSequenceModel(config) for architecture, config in configs.items()
    }
    parameter_counts = {
        architecture: sum(parameter.numel() for parameter in model.parameters())
        for architecture, model in models.items()
    }

    legacy_maximum = max(parameter_counts["gru"], parameter_counts["lstm"])
    assert max(parameter_counts.values()) < 3 * legacy_maximum
    for architecture in ("gru", "lstm"):
        keys = set(models[architecture].state_dict())
        assert "recurrent.weight_ih_l0" in keys
        assert not any(key.startswith("gru_recurrent.") for key in keys)
        assert not any(key.startswith("lstm_recurrent.") for key in keys)
    parallel_keys = set(models["hybrid_parallel"].state_dict())
    assert "hybrid_gate.weight" in parallel_keys

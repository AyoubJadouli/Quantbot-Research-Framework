from __future__ import annotations

import numpy as np
import pytest
import torch

from quantbot.ml.overwiner_action_utility import ActionCoordinateTable
from quantbot.ml.overwiner_architecture_screen import CANONICAL_ACTION_COORDINATES
from quantbot.ml.overwiner_small_gru import (
    ACTION_COUNT,
    BASE_ROUND_TRIP_COST_BPS,
    HIDDEN_SIZE,
    LOOKBACK_MINUTES,
    MAXIMUM_TRAINABLE_PARAMETERS,
    SmallGRUConfig,
    SmallGRUExpectedNet,
    trainable_parameter_count,
)


def _features() -> torch.Tensor:
    generator = torch.Generator().manual_seed(101)
    return torch.randn(2, LOOKBACK_MINUTES, 10, 44, generator=generator)


def test_small_gru_contract_parameter_budget_and_canonical_coordinates() -> None:
    model = SmallGRUExpectedNet(SmallGRUConfig(seed=31, context_dropout=0.0)).eval()
    output = model(_features())

    assert model.gru.num_layers == 1
    assert model.gru.hidden_size == HIDDEN_SIZE == 32
    assert model.gru.bidirectional is False
    assert output.shape == (2, 10, ACTION_COUNT)
    assert bool(torch.isfinite(output).all())
    assert trainable_parameter_count(model) == 13_696
    assert trainable_parameter_count(model) < MAXIMUM_TRAINABLE_PARAMETERS
    torch.testing.assert_close(
        model.action_coordinates,
        torch.from_numpy(np.array(CANONICAL_ACTION_COORDINATES.normalized, copy=True)),
    )
    torch.testing.assert_close(
        model.pair_action_bias_bps,
        torch.full_like(model.pair_action_bias_bps, -BASE_ROUND_TRIP_COST_BPS),
    )
    metadata = model.metadata()
    assert metadata["output_units"] == "bps"
    assert metadata["initial_bias_bps"] == -21.0
    assert metadata["gru_input_size"] == 48
    assert metadata["encoder_topology"] == (
        "shared_per_pair_gru_then_synchronized_market_mean"
    )
    assert metadata["trainable_parameters"] == 13_696


def test_zero_input_starts_close_to_conservative_minus_twenty_one_bps() -> None:
    model = SmallGRUExpectedNet(
        SmallGRUConfig(context_dropout=0.0)
    ).eval()

    with torch.no_grad():
        output = model(torch.zeros(1, LOOKBACK_MINUTES, 10, 44))

    assert float((output + BASE_ROUND_TRIP_COST_BPS).abs().max()) < 0.15


def test_construction_and_eval_output_are_deterministic_for_one_seed() -> None:
    config = SmallGRUConfig(seed=37, context_dropout=0.0)
    first = SmallGRUExpectedNet(config).eval()
    repeated = SmallGRUExpectedNet(config).eval()
    different = SmallGRUExpectedNet(
        SmallGRUConfig(seed=38, context_dropout=0.0)
    ).eval()
    features = _features()

    first_output = first(features)
    repeated_output = repeated(features)
    different_output = different(features)

    torch.testing.assert_close(first_output, repeated_output)
    assert not bool(torch.allclose(first_output, different_output))
    for key, value in first.state_dict().items():
        torch.testing.assert_close(value, repeated.state_dict()[key])


def test_expected_net_scores_backpropagate_finite_gradients_through_gru_and_decoder() -> None:
    model = SmallGRUExpectedNet(
        SmallGRUConfig(seed=41, context_dropout=0.0)
    ).train()
    prediction = model(_features())
    target = torch.linspace(-100.0, 100.0, ACTION_COUNT).reshape(1, 1, -1)
    target = target.expand_as(prediction)

    loss = ((prediction - target) / 100.0).square().mean()
    loss.backward()

    assert torch.isfinite(loss)
    parameters = dict(model.named_parameters())
    required = (
        "gru.weight_ih_l0",
        "gru.weight_hh_l0",
        "context_projection.0.weight",
        "coordinate_projection.0.weight",
        "pair_action_bias_bps",
    )
    for name in required:
        parameter = parameters[name]
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())
    for name, parameter in parameters.items():
        assert parameter.grad is not None, name
        assert bool(torch.isfinite(parameter.grad).all()), name


def test_feature_contract_rejects_future_rows_wrong_dtype_and_nonfinite_values() -> None:
    model = SmallGRUExpectedNet(SmallGRUConfig(context_dropout=0.0))

    with pytest.raises(ValueError, match="features must have shape"):
        model(torch.zeros(1, LOOKBACK_MINUTES + 1, 10, 44))
    with pytest.raises(ValueError, match="features must have shape"):
        model(torch.zeros(1, LOOKBACK_MINUTES, 9, 44))
    with pytest.raises(TypeError, match="float32"):
        model(torch.zeros(1, LOOKBACK_MINUTES, 10, 44, dtype=torch.float64))
    nonfinite = torch.zeros(1, LOOKBACK_MINUTES, 10, 44)
    nonfinite[0, -1, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        model(nonfinite)


def test_reordered_or_noncanonical_action_coordinates_fail_closed() -> None:
    points = list(
        zip(
            CANONICAL_ACTION_COORDINATES.entry_delay_minutes.tolist(),
            CANONICAL_ACTION_COORDINATES.exit_offset_minutes.tolist(),
            strict=True,
        )
    )
    points[0], points[1] = points[1], points[0]
    reordered = ActionCoordinateTable.from_action_points(
        points,
        maximum_lookahead_minutes=68,
    )

    with pytest.raises(ValueError, match="canonical 140-action"):
        SmallGRUExpectedNet(coordinates=reordered)


def test_config_rejects_unsafe_or_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="seed"):
        SmallGRUConfig(seed=-1)
    with pytest.raises(ValueError, match="context_dropout"):
        SmallGRUConfig(context_dropout=1.0)
    with pytest.raises(ValueError, match="target_scale_bps"):
        SmallGRUConfig(target_scale_bps=float("nan"))

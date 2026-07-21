from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import torch

from quantbot.ml.overwiner_action_utility import ActionCoordinateTable
from quantbot.ml.overwiner_architecture_screen import (
    ACTION_COUNT,
    ARCHITECTURES,
    CANONICAL_ACTION_COORDINATES,
    HOLDING_TIMES_MINUTES,
    LOOKBACK_MINUTES,
    MAXIMUM_MODEL_PARAMETERS,
    ArchitectureScreenConfig,
    DilatedTCNActionGraphExpectedNet,
    band_aware_action_adjacency,
    build_architecture,
    cash_aware_regret,
    complete_surface_loss,
    deterministic_fit_positions,
    surface_metrics_numpy,
    trainable_parameter_count,
    validation_lattice_positions,
)


def _features() -> torch.Tensor:
    generator = torch.Generator().manual_seed(71)
    return torch.randn(1, LOOKBACK_MINUTES, 10, 44, generator=generator)


def _action_position(delay: int, holding: int) -> int:
    return (0, 1, 2, 3, 5).index(delay) * len(HOLDING_TIMES_MINUTES) + (
        HOLDING_TIMES_MINUTES.index(holding)
    )


def test_canonical_coordinates_match_the_frozen_five_by_twenty_eight_grid() -> None:
    coordinates = CANONICAL_ACTION_COORDINATES

    assert ACTION_COUNT == 140
    assert coordinates.action_count == ACTION_COUNT
    assert coordinates.maximum_lookahead_minutes == 68
    np.testing.assert_array_equal(np.unique(coordinates.entry_delay_minutes), [0, 1, 2, 3, 5])
    np.testing.assert_array_equal(np.unique(coordinates.holding_minutes), HOLDING_TIMES_MINUTES)
    assert not coordinates.action_ids.flags.writeable


def test_band_aware_graph_has_only_declared_local_edges() -> None:
    adjacency = band_aware_action_adjacency().numpy()

    assert adjacency.shape == (ACTION_COUNT, ACTION_COUNT)
    np.testing.assert_array_equal(adjacency, adjacency.T)
    np.testing.assert_array_equal(np.diag(adjacency), np.ones(ACTION_COUNT))
    assert adjacency[_action_position(0, 7), _action_position(0, 8)] == 1.0
    assert adjacency[_action_position(0, 8), _action_position(0, 12)] == 0.0
    assert adjacency[_action_position(3, 27), _action_position(5, 27)] == 1.0
    assert adjacency[_action_position(0, 27), _action_position(2, 27)] == 0.0
    assert adjacency[_action_position(1, 17), _action_position(2, 18)] == 0.0

    normalized = band_aware_action_adjacency(normalized=True).numpy()
    np.testing.assert_allclose(normalized, normalized.T, atol=1e-7)
    assert bool(np.isfinite(normalized).all())


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_architectures_are_seeded_finite_and_within_parameter_budget(
    architecture: str,
) -> None:
    config = ArchitectureScreenConfig(seed=19, dropout=0.0)
    first = build_architecture(architecture, config).eval()
    repeated = build_architecture(architecture, config).eval()
    features = _features()

    first_output = first(features)
    repeated_output = repeated(features)

    assert first_output.shape == (1, 10, ACTION_COUNT)
    assert bool(torch.isfinite(first_output).all())
    torch.testing.assert_close(first_output, repeated_output)
    assert trainable_parameter_count(first) <= MAXIMUM_MODEL_PARAMETERS
    first_output.mean().backward()
    gradients = [
        parameter.grad
        for parameter in first.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    assert gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)


def test_model_outputs_are_basis_points_and_factory_fails_closed() -> None:
    model = build_architecture(
        "patch_mixer",
        ArchitectureScreenConfig(seed=23, dropout=0.0),
    ).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name != "pair_action_bias_bps":
                parameter.zero_()

    output = model(torch.zeros(1, LOOKBACK_MINUTES, 10, 44))

    torch.testing.assert_close(output, torch.full_like(output, -21.0))
    with pytest.raises(ValueError, match="architecture must be one of"):
        build_architecture("recurrent_retry")
    with pytest.raises(ValueError, match="features must have shape"):
        model(torch.zeros(1, LOOKBACK_MINUTES - 1, 10, 44))
    nonfinite = torch.zeros(1, LOOKBACK_MINUTES, 10, 44)
    nonfinite[0, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        model(nonfinite)


def test_factory_rejects_a_reordered_action_coordinate_table() -> None:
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
        build_architecture("patch_mixer", coordinates=reordered)


def test_depthwise_tcn_block_is_strictly_left_causal() -> None:
    # The private block is exercised through the public model to avoid exposing
    # another runner API. A hook captures every temporal position before the
    # model keeps only the final one.
    model = cast(
        DilatedTCNActionGraphExpectedNet,
        build_architecture(
            "dilated_tcn_graph",
            ArchitectureScreenConfig(seed=29, dropout=0.0),
        ),
    ).eval()
    first_block = model.temporal_blocks[0]
    captured: list[torch.Tensor] = []

    def capture(
        _module: torch.nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        captured.append(output.detach().clone())

    handle = first_block.register_forward_hook(capture)
    baseline = _features()
    model(baseline)
    changed = baseline.clone()
    changed[:, 80:] += 100.0
    model(changed)
    handle.remove()

    assert len(captured) == 2
    torch.testing.assert_close(captured[0][..., :80], captured[1][..., :80])


def test_complete_surface_loss_has_exact_frozen_axis_decomposition() -> None:
    target = torch.zeros(1, 10, ACTION_COUNT)
    global_shift = torch.full_like(target, 100.0, requires_grad=True)

    loss, parts = complete_surface_loss(global_shift, target)
    loss.backward()  # type: ignore[no-untyped-call]

    assert parts["absolute_mse"] == pytest.approx(1.0)
    assert parts["pair_centered_mse"] == pytest.approx(0.0, abs=1e-12)
    assert parts["action_centered_mse"] == pytest.approx(0.0, abs=1e-12)
    assert float(loss.detach()) == pytest.approx(0.25)
    assert global_shift.grad is not None
    assert bool(torch.isfinite(global_shift.grad).all())

    pair_error = torch.arange(10, dtype=torch.float32)[None, :, None].expand_as(target)
    _, pair_parts = complete_surface_loss(pair_error, target)
    assert pair_parts["pair_centered_mse"] > 0.0
    assert pair_parts["action_centered_mse"] == pytest.approx(0.0, abs=1e-12)

    action_error = torch.arange(ACTION_COUNT, dtype=torch.float32)[None, None].expand_as(target)
    _, action_parts = complete_surface_loss(action_error, target)
    assert action_parts["pair_centered_mse"] == pytest.approx(0.0, abs=1e-12)
    assert action_parts["action_centered_mse"] > 0.0


def test_loss_winsorization_matches_numpy_surface_metrics() -> None:
    prediction = torch.full((2, 10, ACTION_COUNT), 500.0)
    target = torch.full_like(prediction, 1_000.0)

    loss, parts = complete_surface_loss(prediction, target)
    metrics = surface_metrics_numpy(prediction.numpy(), target.numpy())

    assert float(loss) == pytest.approx(0.0)
    assert parts["total"] == pytest.approx(0.0)
    assert metrics["total_mse_bps2"] == pytest.approx(float(loss) * 10_000.0)
    invalid = target.clone()
    invalid[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        complete_surface_loss(prediction, invalid)
    with pytest.raises(ValueError, match="finite"):
        surface_metrics_numpy(prediction.numpy(), invalid.numpy())


def test_deterministic_fit_positions_are_distributed_unique_and_pass_seeded() -> None:
    first = deterministic_fit_positions(0, 20_000, seed=31, sample_count=4_096)
    repeated = deterministic_fit_positions(0, 20_000, seed=31, sample_count=4_096)
    second_pass = deterministic_fit_positions(
        0,
        20_000,
        seed=31,
        sample_count=4_096,
        pass_index=1,
    )

    np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(np.sort(first), np.sort(second_pass))
    assert not np.array_equal(first, second_pass)
    assert len(first) == len(np.unique(first)) == 4_096
    assert int(first.min()) >= LOOKBACK_MINUTES - 1
    assert int(first.max()) < 20_000
    assert int(np.diff(np.sort(first)).max()) <= 5
    assert not first.flags.writeable
    with pytest.raises(ValueError, match="sample_count exceeds"):
        deterministic_fit_positions(0, 200, seed=1, sample_count=100)


def test_validation_lattice_is_exactly_sixty_nine_minutes() -> None:
    positions = validation_lattice_positions(1_000, 1_300)

    np.testing.assert_array_equal(positions, [1_000, 1_069, 1_138, 1_207, 1_276])
    np.testing.assert_array_equal(np.diff(positions), np.full(4, 69))
    assert not positions.flags.writeable


def test_cash_aware_regret_abstains_and_applies_one_extra_friction() -> None:
    predicted = np.full((3, 10, ACTION_COUNT), -1.0, dtype=np.float32)
    realized = np.full_like(predicted, -50.0)
    realized[0, 0, 0] = 50.0

    predicted[1, 0, 0] = 20.0
    realized[1, 0, 0] = -30.0
    realized[1, 0, 1] = 50.0

    predicted[2, 0, 0] = 50.0
    realized[2, 0, 0] = 50.0

    regret = cash_aware_regret(predicted, realized)

    # Row 0 chooses cash: oracle trade is +50-10 = +40.
    # Row 1 chooses action 0: realized is -30-10 = -40 while oracle is +40.
    # Row 2 chooses the stressed oracle action and has zero regret.
    np.testing.assert_allclose(regret, [40.0, 80.0, 0.0])
    assert not regret.flags.writeable


def test_config_freezes_loss_weights() -> None:
    with pytest.raises(ValueError, match="frozen"):
        ArchitectureScreenConfig(pair_centered_weight=0.5)
    with pytest.raises(ValueError, match="dropout"):
        ArchitectureScreenConfig(dropout=1.0)

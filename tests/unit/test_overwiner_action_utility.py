from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from quantbot.ml.overwiner import PAIR_COUNT
from quantbot.ml.overwiner_action_utility import (
    ACTION_QUANTILE_LEVELS,
    ActionCoordinateExpectedNetHead,
    ActionCoordinateQuantileHead,
    ActionCoordinateTable,
    ActionUtilityHeadConfig,
    PairActionConstantMeanBaseline,
    PairActionConstantQuantileBaseline,
    SelectionAwareExpectedNetLossConfig,
    action_quantile_loss,
    action_quantiles_to_bps,
    build_action_return_chunk,
    build_action_return_chunk_from_arrays,
    compute_action_quantile_metrics,
    deterministic_action_shard,
    deterministic_action_shards,
    expected_net_loss,
    expected_net_to_bps,
    selection_aware_expected_net_loss,
)
from quantbot.ml.overwiner_set_target_store import (
    ACTION_CAPACITY,
    ACTION_INDEX_SENTINEL,
    OverWinerSetTargetStore,
)


def _coordinates() -> ActionCoordinateTable:
    return ActionCoordinateTable.from_action_points(((0, 2), (1, 4), (5, 68)))


def _manifest(coordinates: ActionCoordinateTable) -> dict[str, object]:
    actions = [
        {
            "action_id": int(coordinates.action_ids[position]),
            "entry_delay_minutes": int(coordinates.entry_delay_minutes[position]),
            "actual_exit_offset_minutes": int(coordinates.exit_offset_minutes[position]),
        }
        for position in range(coordinates.action_count)
    ]
    return {
        "surface_schema": {
            "base_round_trip_cost_bps": 21.0,
            "maximum_lookahead_minutes": coordinates.maximum_lookahead_minutes,
        },
        "vocabulary": {"actions": actions},
    }


def _arrays(rows: int = 72) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float32)
    closes = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float32)
    valid = np.zeros((rows, PAIR_COUNT), dtype=bool)
    valid[0] = True
    opens[1] = 50.0
    opens[6] = 200.0
    closes[2] = 101.0
    closes[4] = 102.0
    closes[68] = 103.0
    return opens, closes, valid


def _store(coordinates: ActionCoordinateTable) -> OverWinerSetTargetStore:
    opens, closes, valid = _arrays()
    compact = np.full(
        (len(opens), PAIR_COUNT, ACTION_CAPACITY),
        ACTION_INDEX_SENTINEL,
        dtype=np.uint8,
    )
    return OverWinerSetTargetStore(
        root=Path("synthetic-action-store"),
        acceptable_action_indices=compact,
        target_valid=valid,
        open_prices=opens,
        close_prices=closes,
        symbols=tuple(f"PAIR{index}" for index in range(PAIR_COUNT)),
        manifest=_manifest(coordinates),
    )


def test_coordinate_table_validates_ids_and_normalizes_declared_timings() -> None:
    coordinates = _coordinates()

    assert coordinates.action_count == 3
    np.testing.assert_array_equal(coordinates.action_ids, [1, 2, 3])
    np.testing.assert_array_equal(coordinates.holding_minutes, [2, 3, 63])
    np.testing.assert_array_equal(coordinates.reservation_minutes, [2, 4, 68])
    np.testing.assert_allclose(
        coordinates.normalized[2],
        [1.0, 1.0, 63.0 / 68.0, 1.0],
    )
    assert not coordinates.normalized.flags.writeable

    with pytest.raises(ValueError, match="largest action exit"):
        ActionCoordinateTable.from_action_points(
            ((0, 2), (1, 4)), maximum_lookahead_minutes=68
        )
    with pytest.raises(ValueError, match="after"):
        ActionCoordinateTable.from_action_points(((2, 2),))


def test_manifest_coordinate_constructor_rejects_noncanonical_ids() -> None:
    actions = [
        {
            "action_id": 1,
            "entry_delay_minutes": 0,
            "actual_exit_offset_minutes": 2,
        },
        {
            "action_id": 3,
            "entry_delay_minutes": 1,
            "actual_exit_offset_minutes": 4,
        },
    ]

    with pytest.raises(ValueError, match="contiguous"):
        ActionCoordinateTable.from_manifest_actions(
            actions, maximum_lookahead_minutes=4
        )


def test_streaming_returns_use_delayed_open_future_close_and_one_21bps_cost() -> None:
    coordinates = _coordinates()
    opens, closes, valid = _arrays()

    chunk = build_action_return_chunk_from_arrays(
        open_prices=opens,
        close_prices=closes,
        target_valid=valid,
        coordinates=coordinates,
        start=0,
        stop=2,
        action_positions=np.asarray([0, 2], dtype=np.int64),
    )

    expected_first = (101.0 / 50.0 - 1.0) * 10_000.0 - 21.0
    expected_last = (103.0 / 200.0 - 1.0) * 10_000.0 - 21.0
    assert chunk.net_bps.shape == (2, PAIR_COUNT, 2)
    np.testing.assert_allclose(chunk.net_bps[0, :, 0], expected_first)
    np.testing.assert_allclose(chunk.net_bps[0, :, 1], expected_last)
    assert bool(chunk.valid[0].all())
    assert not bool(chunk.valid[1].any())
    assert bool(np.isnan(chunk.net_bps[1]).all())

    with pytest.raises(ValueError, match="exactly 21"):
        build_action_return_chunk_from_arrays(
            open_prices=opens,
            close_prices=closes,
            target_valid=valid,
            coordinates=coordinates,
            start=0,
            stop=1,
            round_trip_cost_bps=42.0,
        )


def test_store_wrapper_checks_vocabulary_before_building_returns() -> None:
    coordinates = _coordinates()
    store = _store(coordinates)

    chunk = build_action_return_chunk(store, coordinates, start=0, stop=1)

    assert chunk.net_bps.shape == (1, PAIR_COUNT, 3)
    broken_manifest = _manifest(coordinates)
    surface_value = broken_manifest["surface_schema"]
    assert isinstance(surface_value, dict)
    broken_surface = dict(surface_value)
    broken_surface["base_round_trip_cost_bps"] = 20.0
    broken = OverWinerSetTargetStore(
        root=store.root,
        acceptable_action_indices=store.acceptable_action_indices,
        target_valid=store.target_valid,
        open_prices=store.open_prices,
        close_prices=store.close_prices,
        symbols=store.symbols,
        manifest={**broken_manifest, "surface_schema": broken_surface},
    )
    with pytest.raises(ValueError, match="exactly 21"):
        build_action_return_chunk(broken, coordinates, start=0, stop=1)


def test_low_rank_head_is_monotone_subset_equivalent_and_pointwise_causal() -> None:
    coordinates = ActionCoordinateTable.from_action_points(
        ((0, 2), (0, 5), (1, 6), (2, 10), (5, 12))
    )
    config = ActionUtilityHeadConfig(
        representation_size=8,
        factor_rank=4,
        coordinate_hidden_size=6,
        seed=17,
    )
    head = ActionCoordinateQuantileHead(config, coordinates).eval()
    representation = torch.randn(2, 4, PAIR_COUNT, 8, requires_grad=True)

    full = head(representation)
    positions = torch.tensor([3, 1], dtype=torch.int64)
    subset = head(representation, positions)

    assert full["net_quantiles"].shape == (2, 4, PAIR_COUNT, 5, 5)
    assert bool(torch.all(torch.diff(full["net_quantiles"], dim=-1) >= 0.0))
    torch.testing.assert_close(
        subset["net_quantiles"],
        full["net_quantiles"].index_select(3, positions),
    )

    changed = representation.detach().clone()
    changed[:, 2:] += 100.0
    changed_output = head(changed)["net_quantiles"]
    torch.testing.assert_close(changed_output[:, :2], full["net_quantiles"].detach()[:, :2])


def test_expected_net_head_is_subset_equivalent_pointwise_and_has_finite_gradients() -> None:
    coordinates = ActionCoordinateTable.from_action_points(
        ((0, 2), (0, 5), (1, 6), (2, 10), (5, 12))
    )
    config = ActionUtilityHeadConfig(
        representation_size=8,
        factor_rank=4,
        coordinate_hidden_size=6,
        seed=23,
    )
    head = ActionCoordinateExpectedNetHead(config, coordinates).eval()
    representation = torch.randn(2, 4, PAIR_COUNT, 8)

    full = head(representation)
    positions = torch.tensor([4, 1], dtype=torch.int64)
    subset = head(representation, positions)

    assert full["expected_net"].shape == (2, 4, PAIR_COUNT, 5)
    torch.testing.assert_close(
        subset["expected_net"],
        full["expected_net"].index_select(3, positions),
    )
    changed = representation.clone()
    changed[:, 2:] -= 100.0
    changed_output = head(changed)["expected_net"]
    torch.testing.assert_close(changed_output[:, :2], full["expected_net"][:, :2])

    targets = torch.randn(2, 4, PAIR_COUNT, 5) * 200.0
    valid = torch.ones_like(targets, dtype=torch.bool)
    targets[:, 1, 3, 2] = torch.nan
    valid[:, 1, 3, 2] = False
    loss, parts = expected_net_loss(full, targets, valid)
    loss.backward()  # type: ignore[no-untyped-call]

    assert torch.isfinite(loss)
    assert parts["target_clip_bps"] == 500.0
    assert head.context_projection.weight.grad is not None
    assert bool(torch.isfinite(head.context_projection.weight.grad).all())
    assert head.action_residual.grad is not None
    assert bool(torch.isfinite(head.action_residual.grad).all())


def test_action_pinball_loss_masks_invalid_nan_targets_and_backpropagates() -> None:
    coordinates = ActionCoordinateTable.from_action_points(((0, 2), (1, 5), (2, 8)))
    head = ActionCoordinateQuantileHead(
        ActionUtilityHeadConfig(
            representation_size=6,
            factor_rank=3,
            coordinate_hidden_size=5,
            seed=19,
        ),
        coordinates,
    )
    representation = torch.randn(1, 3, PAIR_COUNT, 6)
    outputs = head(representation)
    targets = torch.randn(1, 3, PAIR_COUNT, 3) * 100.0
    valid = torch.ones_like(targets, dtype=torch.bool)
    valid[:, 1, 4, 2] = False
    targets[:, 1, 4, 2] = torch.nan

    loss, parts = action_quantile_loss(outputs, targets, valid)
    loss.backward()  # type: ignore[no-untyped-call]

    assert torch.isfinite(loss)
    assert parts["valid_action_cells"] == valid.sum().item()
    assert head.context_projection.weight.grad is not None
    assert bool(torch.isfinite(head.context_projection.weight.grad).all())
    assert head.action_residual.grad is not None
    assert bool(torch.isfinite(head.action_residual.grad).all())


def test_uniform_pinball_loss_has_known_value() -> None:
    predicted = torch.zeros(1, 1, PAIR_COUNT, 1, len(ACTION_QUANTILE_LEVELS))
    target = torch.full((1, 1, PAIR_COUNT, 1), torch.nan)
    valid = torch.zeros_like(target, dtype=torch.bool)
    target[0, 0, 0, 0] = 100.0
    valid[0, 0, 0, 0] = True

    mean_loss, _ = action_quantile_loss(
        {"net_quantiles": predicted}, target, valid, reduction="mean"
    )
    sum_loss, _ = action_quantile_loss(
        {"net_quantiles": predicted}, target, valid, reduction="sum"
    )

    assert float(mean_loss) == pytest.approx(0.5)
    assert float(sum_loss) == pytest.approx(2.5)


def test_pair_action_constant_baseline_uses_same_output_and_loss_contract() -> None:
    baseline = PairActionConstantQuantileBaseline(action_count=4)
    reference = torch.zeros(2, 3, PAIR_COUNT, 7)
    positions = torch.tensor([3, 0], dtype=torch.int64)

    outputs = baseline(reference, positions)
    targets = torch.zeros(2, 3, PAIR_COUNT, 2)
    valid = torch.ones_like(targets, dtype=torch.bool)
    loss, _ = action_quantile_loss(outputs, targets, valid)
    loss.backward()  # type: ignore[no-untyped-call]

    assert outputs["net_quantiles"].shape == (2, 3, PAIR_COUNT, 2, 5)
    assert bool(torch.all(torch.diff(outputs["net_quantiles"], dim=-1) >= 0.0))
    assert baseline.raw_quantiles.grad is not None
    assert bool(torch.isfinite(baseline.raw_quantiles.grad).all())


def test_constant_mean_baseline_uses_same_subset_and_gradient_contract() -> None:
    baseline = PairActionConstantMeanBaseline(action_count=4)
    reference = torch.zeros(2, 3, PAIR_COUNT, 7)
    positions = torch.tensor([3, 0], dtype=torch.int64)

    outputs = baseline(reference, positions)
    targets = torch.zeros(2, 3, PAIR_COUNT, 2)
    valid = torch.ones_like(targets, dtype=torch.bool)
    loss, _ = expected_net_loss(outputs, targets, valid)
    loss.backward()  # type: ignore[no-untyped-call]

    assert outputs["expected_net"].shape == (2, 3, PAIR_COUNT, 2)
    np.testing.assert_allclose(expected_net_to_bps(outputs), -21.0)
    assert baseline.expected_net.grad is not None
    assert bool(torch.isfinite(baseline.expected_net.grad).all())


def test_expected_net_loss_exactly_scales_and_winsorizes_for_mse() -> None:
    predicted = torch.zeros(1, 1, PAIR_COUNT, 1)
    predicted[0, 0, 0, 0] = 2.0
    target = torch.full((1, 1, PAIR_COUNT, 1), torch.nan)
    target[0, 0, 0, 0] = 1_000.0
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[0, 0, 0, 0] = True

    mean_loss, parts = expected_net_loss(
        {"expected_net": predicted}, target, valid, reduction="mean"
    )
    sum_loss, _ = expected_net_loss(
        {"expected_net": predicted}, target, valid, reduction="sum"
    )
    converted = expected_net_to_bps({"expected_net": predicted})

    # +1,000 bps is clipped to +500, then scaled to 5.0. Prediction 2.0
    # therefore has exact squared error (2 - 5)^2 = 9.
    assert float(mean_loss) == pytest.approx(9.0)
    assert float(sum_loss) == pytest.approx(9.0)
    assert parts["target_scale_bps"] == 100.0
    assert converted[0, 0, 0, 0] == pytest.approx(200.0)


def test_selection_aware_relative_term_is_invariant_to_common_pair_shift() -> None:
    target = torch.linspace(-300.0, 300.0, PAIR_COUNT).reshape(1, 1, PAIR_COUNT, 1)
    prediction = target / 100.0 + torch.linspace(
        -0.5, 0.5, PAIR_COUNT
    ).reshape(1, 1, PAIR_COUNT, 1)
    valid = torch.ones_like(target, dtype=torch.bool)

    _, original = selection_aware_expected_net_loss(
        {"expected_net": prediction}, target, valid
    )
    shifted_prediction = prediction + 3.0
    shifted_loss, shifted = selection_aware_expected_net_loss(
        {"expected_net": shifted_prediction}, target, valid
    )

    assert shifted["relative_centered_mse"] == pytest.approx(
        original["relative_centered_mse"]
    )
    assert shifted["absolute_mse"] > original["absolute_mse"]
    assert float(shifted_loss) == pytest.approx(
        0.25 * shifted["absolute_mse"]
        + 0.75 * shifted["relative_centered_mse"]
    )


def test_selection_aware_relative_term_penalizes_wrong_pair_ranking() -> None:
    target = torch.linspace(-400.0, 400.0, PAIR_COUNT).reshape(1, 1, PAIR_COUNT, 1)
    valid = torch.ones_like(target, dtype=torch.bool)
    correct_prediction = target / 100.0
    reversed_prediction = torch.flip(correct_prediction, dims=(2,))

    correct_loss, correct = selection_aware_expected_net_loss(
        {"expected_net": correct_prediction}, target, valid
    )
    reversed_loss, reversed_metrics = selection_aware_expected_net_loss(
        {"expected_net": reversed_prediction}, target, valid
    )

    assert correct["relative_centered_mse"] == pytest.approx(0.0, abs=1e-12)
    assert reversed_metrics["relative_centered_mse"] > 0.0
    assert float(reversed_loss) > float(correct_loss)


def test_selection_aware_expected_net_loss_has_finite_gradients() -> None:
    prediction = torch.randn(2, 3, PAIR_COUNT, 4, requires_grad=True)
    target = torch.randn(2, 3, PAIR_COUNT, 4) * 300.0
    valid = torch.ones_like(target, dtype=torch.bool)

    loss, metrics = selection_aware_expected_net_loss(
        {"expected_net": prediction},
        target,
        valid,
        config=SelectionAwareExpectedNetLossConfig(),
    )
    loss.backward()  # type: ignore[no-untyped-call]

    assert torch.isfinite(loss)
    assert prediction.grad is not None
    assert bool(torch.isfinite(prediction.grad).all())
    assert metrics["complete_time_action_cells"] == 2 * 3 * 4
    assert metrics["complete_pair_action_cells"] == 2 * 3 * 4 * PAIR_COUNT


def test_selection_aware_expected_net_loss_requires_complete_pair_cross_section() -> None:
    prediction = torch.zeros(1, 1, PAIR_COUNT, 2)
    target = torch.zeros_like(prediction)
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[0, 0, 9, 1] = False

    _, metrics = selection_aware_expected_net_loss(
        {"expected_net": prediction}, target, valid
    )

    assert metrics["complete_time_action_cells"] == 1.0
    assert metrics["dropped_incomplete_time_action_cells"] == 1.0
    no_complete = valid[..., 1:].clone()
    with pytest.raises(ValueError, match="all-pair valid"):
        selection_aware_expected_net_loss(
            {"expected_net": prediction[..., 1:]},
            target[..., 1:],
            no_complete,
        )
    with pytest.raises(ValueError, match="valid must be bool"):
        selection_aware_expected_net_loss(
            {"expected_net": prediction}, target, valid.to(torch.float32)
        )


def test_numpy_metrics_report_pinball_coverage_and_reject_crossing() -> None:
    outputs = {
        "net_quantiles": torch.zeros(1, 1, PAIR_COUNT, 1, len(ACTION_QUANTILE_LEVELS))
    }
    predicted = action_quantiles_to_bps(outputs)
    realized = np.zeros((1, 1, PAIR_COUNT, 1), dtype=np.float32)
    valid = np.zeros_like(realized, dtype=bool)
    valid[..., 0, 0] = True

    metrics = compute_action_quantile_metrics(predicted, realized, valid)
    payload = metrics.to_dict()

    assert metrics.valid_action_cells == 1
    assert metrics.mean_pinball_bps == pytest.approx(0.0)
    assert payload["coverage_q10"] == pytest.approx(1.0)
    crossing = predicted.copy()
    crossing[..., 1] = -1.0
    with pytest.raises(ValueError, match="monotone"):
        compute_action_quantile_metrics(crossing, realized, valid)


def test_seven_deterministic_shards_form_one_complete_cycle() -> None:
    first = deterministic_action_shards(action_count=140, shard_count=7, seed=31)
    repeated = deterministic_action_shards(action_count=140, shard_count=7, seed=31)

    assert len(first) == 7
    assert {len(shard) for shard in first} == {20}
    np.testing.assert_array_equal(
        np.sort(np.concatenate(first)), np.arange(140, dtype=np.int64)
    )
    for left, right in zip(first, repeated, strict=True):
        np.testing.assert_array_equal(left, right)
        assert not left.flags.writeable
    for epoch in range(1, 8):
        np.testing.assert_array_equal(
            deterministic_action_shard(
                epoch, action_count=140, shard_count=7, seed=31
            ),
            first[epoch - 1],
        )
    np.testing.assert_array_equal(
        deterministic_action_shard(8, action_count=140, shard_count=7, seed=31),
        first[0],
    )

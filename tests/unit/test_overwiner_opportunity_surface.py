from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_opportunity_surface import (
    NearOptimalPointConfig,
    OpportunitySurfaceSchema,
    OpportunitySurfaceTargets,
    SetValuedOpportunityTargets,
    build_opportunity_surface_targets,
    extract_near_optimal_opportunity_points,
    iter_opportunity_surface_target_chunks,
    summarize_opportunity_surface,
)


def _prices(rows: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float64)
    closes = opens.copy()
    availability = np.ones_like(opens, dtype=bool)
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS
    return opens, closes, availability, timestamps


def _axis_index(values: tuple[int, ...] | tuple[float, ...], value: int | float) -> int:
    return values.index(value)


def test_default_schema_freezes_grid_cost_and_mechanical_purge() -> None:
    schema = OpportunitySurfaceSchema()

    assert schema.value_shape_tail == (PAIR_COUNT, 5, 4, 7, 4)
    assert schema.mask_shape_tail == (PAIR_COUNT, 5, 4, 7)
    assert schema.minimum_lookahead_minutes == 2
    assert schema.maximum_lookahead_minutes == 68
    assert schema.purge_minutes == 68
    assert schema.base_round_trip_cost_bps == 21.0
    assert schema.extra_friction_bps == (0.0, 5.0, 10.0, 20.0)
    assert schema.metadata()["authority"] == "target_only_no_policy_selection"


def test_targets_use_delayed_next_open_future_close_and_all_cost_stresses() -> None:
    opens, closes, availability, timestamps = _prices()
    opens[1, 0] = 200.0
    closes[5, 0] = 202.0
    opens[2, 1] = 50.0
    closes[6, 1] = 50.5
    closes[0, :] = 9_999.0  # The completed decision close is not an entry price.
    schema = OpportunitySurfaceSchema()

    targets = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        decision_start=0,
        decision_stop=1,
        schema=schema,
    )
    d0 = _axis_index(schema.entry_delays_minutes, 0)
    d1 = _axis_index(schema.entry_delays_minutes, 1)
    h5 = _axis_index(schema.holding_minutes, 5)
    j0 = _axis_index(schema.exit_jitters_minutes, 0)
    c0 = _axis_index(schema.extra_friction_bps, 0.0)
    c20 = _axis_index(schema.extra_friction_bps, 20.0)

    assert targets.net_return_bps.shape == (1, *schema.value_shape_tail)
    assert targets.valid_mask.shape == (1, *schema.mask_shape_tail)
    assert targets.net_return_bps[0, 0, d0, h5, j0, c0] == pytest.approx(79.0)
    assert targets.net_return_bps[0, 0, d0, h5, j0, c20] == pytest.approx(59.0)
    assert targets.net_return_bps[0, 1, d1, h5, j0, c0] == pytest.approx(79.0)
    np.testing.assert_array_equal(targets.decision_indices, np.array([0], dtype=np.int64))
    assert targets.complete_surface_mask[0].all()


def test_path_availability_gaps_and_tail_rows_fail_closed_per_cell() -> None:
    opens, closes, availability, timestamps = _prices()
    availability[3, 0] = False
    opens[3, 0] = np.nan
    closes[3, 0] = np.nan
    timestamps[20:] += ONE_MINUTE_NS  # One missing minute between rows 19 and 20.
    schema = OpportunitySurfaceSchema()
    targets = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
    )
    d0 = _axis_index(schema.entry_delays_minutes, 0)
    h5 = _axis_index(schema.holding_minutes, 5)
    early = _axis_index(schema.exit_jitters_minutes, -3)  # exit row t + 2
    regular = _axis_index(schema.exit_jitters_minutes, 0)  # exit row t + 5

    assert targets.valid_mask[0, 0, d0, h5, early]
    assert not targets.valid_mask[0, 0, d0, h5, regular]
    assert targets.valid_mask[0, 1, d0, h5, regular]
    assert not targets.valid_mask[18, :, d0, h5, early].any()
    assert not targets.valid_mask[-1].any()
    assert np.isnan(targets.net_return_bps[-1]).all()


def test_generator_chunks_cover_every_decision_once_in_order() -> None:
    opens, closes, availability, timestamps = _prices(rows=12)

    chunks = list(
        iter_opportunity_surface_target_chunks(
            open_prices=opens,
            close_prices=closes,
            availability=availability,
            timestamps=timestamps,
            chunk_size=5,
        )
    )

    assert [len(chunk.decision_indices) for chunk in chunks] == [5, 5, 2]
    np.testing.assert_array_equal(
        np.concatenate([chunk.decision_indices for chunk in chunks]),
        np.arange(12, dtype=np.int64),
    )


def test_eerv_is_pair_local_and_requires_a_complete_surface() -> None:
    schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0,),
        holding_minutes=(5,),
        exit_jitters_minutes=(0,),
        extra_friction_bps=(0.0, 20.0),
    )
    surface = np.empty((1, PAIR_COUNT, *schema.value_shape_tail[1:]), dtype=np.float32)
    surface[:, 0] = np.array([6.0, 4.0], dtype=np.float32)
    surface[:, 1:] = -100.0
    mask = np.ones((1, PAIR_COUNT, *schema.mask_shape_tail[1:]), dtype=bool)
    mask[:, 2, 0, 0, 0] = False

    summary = summarize_opportunity_surface(
        surface,
        mask,
        schema=schema,
        buffer_bps=5.0,
    )

    assert summary.eerv_bps[0, 0] == pytest.approx(0.5)
    assert summary.robust_positive_fraction[0, 0] == pytest.approx(0.5)
    assert summary.eerv_bps[0, 1] == pytest.approx(0.0)
    assert summary.robust_positive_fraction[0, 1] == pytest.approx(0.0)
    assert np.isnan(summary.eerv_bps[0, 2])
    assert not summary.complete_surface_mask[0, 2]


def test_output_contains_no_hindsight_selection_field() -> None:
    names = {
        field.name
        for output_type in (OpportunitySurfaceTargets, SetValuedOpportunityTargets)
        for field in fields(output_type)
    }

    assert not any(token in name for name in names for token in ("winner", "best", "selected"))


def test_set_valued_defaults_and_fewer_than_five_additional_points() -> None:
    opens, closes, availability, timestamps = _prices(rows=10)
    closes[2, 0] = 100.5  # +50 gross, +29 after the 21 bps baseline cost.
    closes[3, 0] = 100.45  # +45 gross, +24 net and 5 bps regret.
    schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0,),
        holding_minutes=(2, 3),
        exit_jitters_minutes=(0,),
        extra_friction_bps=(0.0, 5.0),
    )
    surface = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
        decision_stop=1,
    )

    points = extract_near_optimal_opportunity_points(surface)

    assert points.point_config.maximum_additional_points == 5
    assert points.point_config.minimum_net_bps == 0.0
    assert points.point_config.maximum_regret_bps == 20.0
    assert points.valid_counts[0, 0] == 2
    np.testing.assert_array_equal(points.valid_mask[0, 0], [True, True, False, False, False, False])
    np.testing.assert_array_equal(points.entry_delay_minutes[0, 0, :2], [0, 0])
    np.testing.assert_array_equal(points.exit_offset_minutes[0, 0, :2], [2, 3])
    np.testing.assert_allclose(points.net_return_bps[0, 0, :2], [29.0, 24.0], atol=1e-3)
    np.testing.assert_allclose(points.regret_bps[0, 0, :2], [0.0, 5.0], atol=1e-3)
    np.testing.assert_array_equal(
        points.anchor_flag[0, 0], [True, False, False, False, False, False]
    )
    assert np.all(points.entry_delay_minutes[0, 0, 2:] == -1)
    assert np.isnan(points.net_return_bps[0, 0, 2:]).all()
    assert points.valid_counts[0, 1] == 0


def test_set_valued_points_deduct_fee_and_require_strictly_positive_net() -> None:
    opens, closes, availability, timestamps = _prices(rows=6)
    closes[2, 0] = 100.20  # +20 gross, -1 after fee: rejected.
    closes[2, 1] = 100.22  # +22 gross, +1 after fee: retained.
    schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0,),
        holding_minutes=(2,),
        exit_jitters_minutes=(0,),
        extra_friction_bps=(0.0,),
    )
    surface = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
        decision_stop=1,
    )

    points = extract_near_optimal_opportunity_points(surface)

    assert points.valid_counts[0, 0] == 0
    assert points.valid_counts[0, 1] == 1
    assert points.net_return_bps[0, 1, 0] == pytest.approx(1.0, abs=1e-3)
    assert points.point_config.metadata()["cost_basis"] == "baseline_21_bps_round_trip"


def test_equal_net_anchor_prefers_later_entry_then_later_exit() -> None:
    opens, closes, availability, timestamps = _prices(rows=8)
    closes[2, 0] = 100.5
    closes[3, 0] = 100.5
    schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0, 1),
        holding_minutes=(2,),
        exit_jitters_minutes=(0,),
        extra_friction_bps=(0.0,),
    )
    surface = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
        decision_stop=1,
    )

    points = extract_near_optimal_opportunity_points(surface)

    assert points.valid_counts[0, 0] == 2
    assert points.entry_delay_minutes[0, 0, 0] == 1
    assert points.exit_offset_minutes[0, 0, 0] == 3
    assert points.entry_delay_minutes[0, 0, 1] == 0
    assert points.exit_offset_minutes[0, 0, 1] == 2


def test_point_identity_deduplicates_equivalent_hold_jitter_cells() -> None:
    opens, closes, availability, timestamps = _prices(rows=8)
    closes[2:5, 0] = [100.6, 100.5, 100.4]
    schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0,),
        holding_minutes=(2, 3),
        exit_jitters_minutes=(0, 1),
        extra_friction_bps=(0.0,),
    )
    surface = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
        decision_stop=1,
    )

    points = extract_near_optimal_opportunity_points(
        surface,
        config=NearOptimalPointConfig(maximum_regret_bps=30.0),
    )

    assert points.valid_counts[0, 0] == 3
    assert len(set(points.exit_offset_minutes[0, 0, :3].tolist())) == 3


def test_alternative_must_be_nearby_or_no_earlier_on_both_coordinates() -> None:
    opens, closes, availability, timestamps = _prices(rows=20)
    closes[5, 0] = 100.4
    closes[10, 0] = 100.5
    schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0, 5),
        holding_minutes=(5,),
        exit_jitters_minutes=(0,),
        extra_friction_bps=(0.0,),
    )
    surface = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
        decision_stop=1,
    )

    points = extract_near_optimal_opportunity_points(surface)

    assert points.valid_counts[0, 0] == 1
    assert points.entry_delay_minutes[0, 0, 0] == 5
    assert points.exit_offset_minutes[0, 0, 0] == 10


def test_set_valued_extraction_fails_closed_on_incomplete_surface() -> None:
    opens, closes, availability, timestamps = _prices(rows=8)
    closes[2, 0] = 101.0
    availability[3, 0] = False
    opens[3, 0] = np.nan
    closes[3, 0] = np.nan
    schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0,),
        holding_minutes=(2, 3),
        exit_jitters_minutes=(0,),
        extra_friction_bps=(0.0,),
    )
    surface = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
        decision_stop=1,
    )

    points = extract_near_optimal_opportunity_points(surface)

    assert not surface.complete_surface_mask[0, 0]
    assert points.valid_counts[0, 0] == 0
    assert not points.valid_mask[0, 0].any()
    assert np.isnan(points.net_return_bps[0, 0]).all()


def test_set_valued_output_revalidates_mutable_arrays_fail_closed() -> None:
    opens, closes, availability, timestamps = _prices(rows=6)
    closes[2, 0] = 100.5
    schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0,),
        holding_minutes=(2,),
        exit_jitters_minutes=(0,),
        extra_friction_bps=(0.0,),
    )
    surface = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
        decision_stop=1,
    )
    points = extract_near_optimal_opportunity_points(surface)
    points.valid_counts[0, 0] = 2

    with pytest.raises(ValueError, match="match valid_counts"):
        points.__post_init__()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"base_round_trip_cost_bps": 20.0}, "must remain 21"),
        ({"entry_delays_minutes": (0, 1, 1)}, "unique and strictly increasing"),
        (
            {"holding_minutes": (1,), "exit_jitters_minutes": (-3, 0)},
            "at or after its entry candle",
        ),
        ({"extra_friction_bps": (5.0, 10.0)}, "zero baselines"),
    ],
)
def test_schema_rejects_cost_drift_or_ambiguous_axes(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        OpportunitySurfaceSchema(**kwargs)  # type: ignore[arg-type]


def test_input_schema_rejects_wrong_pairs_and_bad_available_prices() -> None:
    opens, closes, availability, timestamps = _prices()
    with pytest.raises(ValueError, match="shape"):
        build_opportunity_surface_targets(
            open_prices=opens[:, :-1],
            close_prices=closes[:, :-1],
            availability=availability[:, :-1],
            timestamps=timestamps,
        )

    opens[2, 3] = 0.0
    with pytest.raises(ValueError, match="finite positive"):
        build_opportunity_surface_targets(
            open_prices=opens,
            close_prices=closes,
            availability=availability,
            timestamps=timestamps,
        )

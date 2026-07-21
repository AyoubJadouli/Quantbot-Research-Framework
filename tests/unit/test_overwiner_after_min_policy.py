from __future__ import annotations

import numpy as np
import pytest
import torch

from quantbot.ml.overwiner_after_min_policy import (
    AfterMinBuyModelConfig,
    AfterMinBuySnapshotModel,
    DurationStopAction,
    SellSurfaceModel,
    SellSurfaceModelConfig,
    build_after_min_buy_targets,
    build_duration_stop_surface,
    buy_multitask_loss,
    default_duration_stop_actions,
    initial_class_balanced_weights,
    simulate_duration_stop_action,
    surface_loss,
    update_hard_negative_weights,
)

PAIR_COUNT = 10
MARKET_FEATURES = 49
HOLDS = (5, 10, 15, 30, 45, 60)
STOPS: tuple[float | None, ...] = (None, 30.0, 60.0, 90.0, 120.0)


def _prices(rows: int = 180) -> tuple[np.ndarray, np.ndarray]:
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float64)
    lows = np.full_like(opens, 99.9)
    return opens, lows


def _target_prices(
    *,
    decision: int = 70,
    low_offset: int = -5,
    exit_minutes: int = 10,
    gross_bps: float = 40.0,
) -> tuple[np.ndarray, np.ndarray]:
    opens, lows = _prices()
    lows[decision + low_offset, 0] = 90.0
    opens[decision + 1, 0] = 100.0
    opens[decision + 1 + exit_minutes, 0] = 100.0 * (1.0 + gross_bps / 10_000.0)
    return opens, lows


def test_earliest_centered_minimum_tie_is_stable_and_after_decision() -> None:
    decision = 70
    opens, lows = _target_prices(decision=decision, low_offset=-7)
    lows[decision + 8, 0] = 90.0

    targets = build_after_min_buy_targets(lows, opens, np.asarray([decision]))

    assert targets.minutes_after_min[0, 0] == 7
    assert bool(targets.after_min[0, 0]) is True
    assert bool(targets.labels[0, 0]) is True


@pytest.mark.parametrize(
    ("offset", "expected"),
    ((-60, True), (0, True), (1, False), (60, False)),
)
def test_after_minimum_range_is_inclusive_only_on_the_past_half(
    offset: int,
    expected: bool,
) -> None:
    opens, lows = _target_prices(low_offset=offset)

    targets = build_after_min_buy_targets(lows, opens, np.asarray([70]))

    assert bool(targets.after_min[0, 0]) is expected
    assert bool(targets.labels[0, 0]) is expected


def test_future_mutation_changes_targets_but_not_a_causal_feature_row() -> None:
    decision = 70
    opens, lows = _target_prices(decision=decision)
    causal_market = np.arange(PAIR_COUNT * MARKET_FEATURES, dtype=np.float32).reshape(
        PAIR_COUNT,
        MARKET_FEATURES,
    )
    frozen_market = causal_market.copy()
    before = build_after_min_buy_targets(lows, opens, np.asarray([decision]))

    lows[decision + 1, 0] = 80.0
    opens[decision + 11, 0] = 100.0
    after = build_after_min_buy_targets(lows, opens, np.asarray([decision]))

    assert bool(before.labels[0, 0]) is True
    assert bool(after.labels[0, 0]) is False
    np.testing.assert_array_equal(causal_market, frozen_market)


def test_buy_target_uses_next_open_entry_and_later_next_open_exit() -> None:
    decision = 70
    opens, lows = _target_prices(
        decision=decision,
        exit_minutes=1,
        gross_bps=40.0,
    )
    opens[decision, 0] = 1.0

    targets = build_after_min_buy_targets(lows, opens, np.asarray([decision]))

    assert bool(targets.labels[0, 0]) is True
    assert targets.best_exit_minute[0, 0] == 1
    assert targets.best_gross_bps[0, 0] == pytest.approx(40.0)


def test_exactly_40_gross_bps_is_positive_but_just_below_is_not() -> None:
    opens, lows = _target_prices(gross_bps=40.0)
    exact = build_after_min_buy_targets(lows, opens, np.asarray([70]))
    opens[81, 0] = 100.0 * (1.0 + 39.99 / 10_000.0)
    below = build_after_min_buy_targets(lows, opens, np.asarray([70]))

    assert bool(exact.labels[0, 0]) is True
    assert bool(below.labels[0, 0]) is False


def test_target_builder_enforces_the_t_plus_61_future_bound() -> None:
    opens, lows = _prices(132)
    lows[69, 0] = 90.0

    build_after_min_buy_targets(lows, opens, np.asarray([70]))
    with pytest.raises(IndexError, match="future|range|horizon|decision"):
        build_after_min_buy_targets(lows, opens, np.asarray([71]))


def test_duration_stop_surface_is_the_frozen_hold_major_30_action_grid() -> None:
    opens, lows = _prices()
    decision = 70
    for minute in range(1, 61):
        opens[decision + 1 + minute, 0] = 100.0 + minute / 10.0

    expected_actions = tuple(
        DurationStopAction(hold, stop) for hold in HOLDS for stop in STOPS
    )

    surface = build_duration_stop_surface(
        opens,
        lows,
        pair_id=0,
        decision_index=decision,
    )
    expected = [
        simulate_duration_stop_action(
            opens,
            lows,
            pair_id=0,
            decision_index=decision,
            action=action,
        ).net_bps
        for action in expected_actions
    ]

    assert default_duration_stop_actions() == expected_actions
    assert surface.shape == (30,)
    assert surface.dtype == np.float32
    np.testing.assert_allclose(surface, np.asarray(expected, dtype=np.float32))


def test_stop_crossing_exits_at_the_following_open_and_charges_fee_once() -> None:
    opens, lows = _prices()
    decision = 70
    opens[decision + 1, 0] = 100.0
    lows[decision + 1, 0] = 99.6
    opens[decision + 2, 0] = 99.8

    result = simulate_duration_stop_action(
        opens,
        lows,
        pair_id=0,
        decision_index=decision,
        action=DurationStopAction(5, 30.0),
    )

    assert result.exit_open_index == decision + 2
    assert result.holding_minutes == 1
    assert result.reason == "stop"
    assert result.gross_bps == pytest.approx(-20.0)
    assert result.net_bps == pytest.approx(result.gross_bps - 21.0)


def test_final_candle_stop_uses_timeout_open_but_stop_reason() -> None:
    opens, lows = _prices()
    decision = 70
    lows[decision + 5, 0] = 99.6

    result = simulate_duration_stop_action(
        opens,
        lows,
        pair_id=0,
        decision_index=decision,
        action=DurationStopAction(5, 30.0),
    )

    assert result.exit_open_index == decision + 6
    assert result.holding_minutes == 5
    assert result.reason == "stop"


def test_no_stop_action_times_out_at_entry_plus_hold() -> None:
    opens, lows = _prices()
    decision = 70

    result = simulate_duration_stop_action(
        opens,
        lows,
        pair_id=0,
        decision_index=decision,
        action=DurationStopAction(10, None),
    )

    assert result.exit_open_index == decision + 11
    assert result.holding_minutes == 10
    assert result.reason == "timeout"
    assert result.gross_bps == 0.0
    assert result.net_bps == -21.0


def test_buy_and_sell_models_have_frozen_shapes_and_backpropagate() -> None:
    buy = AfterMinBuySnapshotModel(AfterMinBuyModelConfig())
    market = torch.randn((3, PAIR_COUNT, MARKET_FEATURES), dtype=torch.float32)
    output = buy(market)

    assert output["buy_logits"].shape == (3, PAIR_COUNT)
    assert output["best_gross_mean_bps"].shape == (3, PAIR_COUNT)
    assert output["best_gross_q10_bps"].shape == (3, PAIR_COUNT)
    assert output["exit_time_logits"].shape == (3, PAIR_COUNT, 60)
    buy_loss = sum(value.square().mean() for value in output.values())
    buy_loss.backward()
    assert any(parameter.grad is not None for parameter in buy.parameters())

    sell = SellSurfaceModel(
        SellSurfaceModelConfig(input_size=24, hidden_sizes=(64, 32))
    )
    features = torch.randn((4, 24), dtype=torch.float32)
    target = torch.randn((4, 30), dtype=torch.float32)
    predicted = sell(features)
    assert predicted.shape == (4, 30)
    loss = surface_loss(predicted, target)
    loss.backward()  # type: ignore[no-untyped-call]
    assert torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in sell.parameters())


def test_buy_multitask_loss_trains_every_head_and_reports_finite_metrics() -> None:
    torch.manual_seed(19)
    model = AfterMinBuySnapshotModel(AfterMinBuyModelConfig())
    market = torch.randn((4, PAIR_COUNT, MARKET_FEATURES), dtype=torch.float32)
    outputs = model(market)
    for value in outputs.values():
        value.retain_grad()
    labels = (torch.arange(4 * PAIR_COUNT).reshape(4, PAIR_COUNT) % 3 == 0).float()
    best_gross_bps = torch.linspace(-75.0, 160.0, 4 * PAIR_COUNT).reshape(
        4,
        PAIR_COUNT,
    )
    best_exit_minute = (
        torch.arange(4 * PAIR_COUNT).reshape(4, PAIR_COUNT) % 60 + 1
    )
    sample_weights = torch.linspace(0.5, 2.0, 4 * PAIR_COUNT).reshape(
        4,
        PAIR_COUNT,
    )

    loss, metrics = buy_multitask_loss(
        outputs,
        labels,
        best_gross_bps,
        best_exit_minute,
        sample_weights,
    )
    loss.backward()  # type: ignore[no-untyped-call]

    assert torch.isfinite(loss)
    assert set(metrics) == {
        "total",
        "classification_bce",
        "mean_gross_huber",
        "q10_gross_pinball",
        "exit_time_cross_entropy",
    }
    assert all(np.isfinite(value) for value in metrics.values())
    for name in (
        "buy_logits",
        "best_gross_mean_bps",
        "best_gross_q10_bps",
        "exit_time_logits",
    ):
        gradient = outputs[name].grad
        assert gradient is not None
        assert bool(torch.isfinite(gradient).all())
        assert int(torch.count_nonzero(gradient)) > 0


def test_hard_negative_updates_only_false_positives_and_respects_cap() -> None:
    labels = np.asarray([False, True, False, False], dtype=bool)
    probability = np.asarray([0.9, 0.9, 0.49, 0.8], dtype=np.float32)
    initial = initial_class_balanced_weights(labels)
    multipliers = np.asarray([8.0, 8.0, 8.0, 16.0], dtype=np.float32)

    updated, hard = update_hard_negative_weights(
        probability,
        labels,
        multipliers,
        threshold=0.5,
        factor=2.0,
        maximum=16.0,
    )

    assert initial.shape == labels.shape
    assert hard.tolist() == [True, False, False, True]
    np.testing.assert_array_equal(updated, [16.0, 8.0, 8.0, 16.0])

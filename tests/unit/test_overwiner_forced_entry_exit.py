from __future__ import annotations

import numpy as np
import pytest
import torch

from quantbot.ml.overwiner_forced_entry_exit import (
    DEFAULT_TIMEOUTS,
    MARKET_INPUT_COUNT,
    MAXIMUM_TIMEOUT_MINUTES,
    PAIR_COUNT,
    EntryTargets,
    ForcedEntryExitModelConfig,
    ForcedEntryModel,
    ForcedExitModel,
    build_entry_targets,
    build_exit_samples,
    decode_entry_actions,
    forced_entry_loss,
    forced_exit_loss,
    replay_forced_policy,
    scale_safe_ohlcv_channels,
    select_forced_entry,
)


def _prices(rows: int = 80) -> tuple[np.ndarray, ...]:
    base = 100.0 + np.arange(rows, dtype=np.float64)[:, None] * 0.05
    opens = np.repeat(base, PAIR_COUNT, axis=1)
    closes = opens * 1.0001
    highs = np.maximum(opens, closes) * 1.0005
    lows = np.minimum(opens, closes) * 0.9995
    volume = np.full_like(opens, 1000.0)
    return opens, highs, lows, closes, volume


def test_scale_safe_ohlcv_channels_are_causal_and_finite() -> None:
    opens, highs, lows, closes, volume = _prices(4)
    seed = np.full(PAIR_COUNT, 99.5)

    result = scale_safe_ohlcv_channels(
        opens,
        highs,
        lows,
        closes,
        volume,
        previous_close_seed=seed,
    )

    assert result.shape == (4, PAIR_COUNT, 5)
    assert np.isfinite(result).all()
    changed = closes.copy()
    changed[-1] *= 10.0
    changed_high = highs.copy()
    changed_high[-1] *= 10.0
    mutated = scale_safe_ohlcv_channels(
        opens,
        changed_high,
        lows,
        changed,
        volume,
        previous_close_seed=seed,
    )
    np.testing.assert_array_equal(result[:-1], mutated[:-1])
    chunk = scale_safe_ohlcv_channels(
        opens[2:],
        highs[2:],
        lows[2:],
        closes[2:],
        volume[2:],
        previous_close_seed=closes[1],
    )
    np.testing.assert_array_equal(result[2:], chunk)


def test_entry_targets_use_next_open_and_charge_fee_once() -> None:
    opens, *_ = _prices()
    opens[1, 0] = 100.0
    opens[6, 0] = 101.0

    result = build_entry_targets(opens, np.asarray([0]), round_trip_cost_bps=21.0)

    assert result.realized_net_bps[0, 0, 0] == pytest.approx(79.0)
    before = result.realized_net_bps.copy()
    opens[0] = 1_000_000.0
    after = build_entry_targets(opens, np.asarray([0]), round_trip_cost_bps=21.0)
    np.testing.assert_allclose(before, after.realized_net_bps)


def test_entry_targets_stable_tie_and_action_decode() -> None:
    opens = np.full((70, PAIR_COUNT), 100.0)
    result = build_entry_targets(opens, np.asarray([0]))

    assert result.best_action.tolist() == [0]
    pair, timeout = decode_entry_actions(result.best_action)
    assert pair.tolist() == [0]
    assert timeout.tolist() == [5]


def test_forced_entry_has_no_cash_action_even_when_all_scores_negative() -> None:
    scores = np.full((PAIR_COUNT, len(DEFAULT_TIMEOUTS)), -100.0)
    scores[3, 2] = -99.0

    pair, timeout, score, margin = select_forced_entry(scores)

    assert (pair, timeout, score, margin) == (3, 30, -99.0, 1.0)


def test_exit_samples_use_broad_pairs_and_next_open_targets() -> None:
    opens, highs, lows, closes, _ = _prices(120)
    decisions = np.arange(40, dtype=np.int64)

    result = build_exit_samples(
        opens,
        highs,
        lows,
        closes,
        decisions,
        np.full(PAIR_COUNT, 100.0),
        elapsed_grid=(1, 2),
    )

    result.validate()
    assert len(result.current_index) > len(decisions)
    assert set(zip(result.pair_id, result.timeout_minutes, strict=True)) == {
        (pair, timeout)
        for pair in range(PAIR_COUNT)
        for timeout in DEFAULT_TIMEOUTS
    }
    assert result.acceptable_remaining_mask.shape[1] == MAXIMUM_TIMEOUT_MINUTES
    assert result.sell_next_open.dtype == np.dtype("bool")


def test_entry_and_exit_model_shapes_and_future_batch_invariance() -> None:
    config = ForcedEntryExitModelConfig()
    entry = ForcedEntryModel(config)
    exit_model = ForcedExitModel(config)
    market = torch.zeros((2, PAIR_COUNT, MARKET_INPUT_COUNT), dtype=torch.float32)

    scores = entry(market)
    outputs = exit_model(
        market,
        market,
        torch.tensor([0, 1]),
        torch.zeros((2, 7), dtype=torch.float32),
    )

    assert scores.shape == (2, PAIR_COUNT, len(DEFAULT_TIMEOUTS))
    assert outputs["sell_logit"].shape == (2,)
    assert outputs["remaining_logits"].shape == (2, MAXIMUM_TIMEOUT_MINUTES)
    entry.eval()
    first = entry(market)[0].detach().clone()
    market[1] = 9.0
    second = entry(market)[0].detach()
    torch.testing.assert_close(first, second)


def test_losses_are_finite_and_backpropagate() -> None:
    config = ForcedEntryExitModelConfig()
    entry = ForcedEntryModel(config)
    exit_model = ForcedExitModel(config)
    market = torch.randn((3, PAIR_COUNT, MARKET_INPUT_COUNT), dtype=torch.float32)
    target = torch.randn((3, PAIR_COUNT, len(DEFAULT_TIMEOUTS))) * 20.0
    best = target.reshape(3, -1).argmax(dim=1)
    entry_total, _ = forced_entry_loss(entry(market), target, best)
    entry_total.backward()
    assert torch.isfinite(entry_total)

    mask = torch.zeros((3, MAXIMUM_TIMEOUT_MINUTES), dtype=torch.bool)
    mask[:, 0] = True
    output = exit_model(
        market,
        market,
        torch.tensor([0, 1, 2]),
        torch.zeros((3, 7), dtype=torch.float32),
    )
    feasible = torch.ones_like(mask)
    exit_total, _ = forced_exit_loss(output, mask, feasible, torch.ones(3))
    exit_total.backward()
    assert torch.isfinite(exit_total)


def test_entry_target_validation_rejects_cash_sentinel() -> None:
    invalid = EntryTargets(
        realized_net_bps=np.zeros((1, PAIR_COUNT, 4), dtype=np.float32),
        ranking_utility_bps=np.zeros((1, PAIR_COUNT, 4), dtype=np.float32),
        best_action=np.asarray([-1]),
        timeouts=DEFAULT_TIMEOUTS,
    )
    with pytest.raises(ValueError, match="out of range"):
        invalid.validate()


def test_forced_replay_immediately_reenters_and_times_out() -> None:
    rows = 20
    opens, highs, lows, closes, _ = _prices(rows)
    config = ForcedEntryExitModelConfig(context_size=8, pair_hidden=8, exit_hidden=12)
    exit_model = ForcedExitModel(config)
    with torch.no_grad():
        for parameter in exit_model.parameters():
            parameter.zero_()
        exit_model.sell_head.bias.fill_(-100.0)
        exit_model.remaining_head.bias[1] = 10.0
    scores = np.full((rows, PAIR_COUNT, len(DEFAULT_TIMEOUTS)), -100.0, dtype=np.float32)
    scores[:, 0, 0] = 1.0
    contexts = np.zeros((rows, PAIR_COUNT, config.context_size), dtype=np.float32)

    result = replay_forced_policy(
        scores,
        contexts,
        exit_model,
        opens,
        highs,
        lows,
        closes,
        np.full(PAIR_COUNT, 100.0),
        start_open_index=1,
        end_open_index=13,
        sell_probability_threshold=0.5,
    )

    result.validate()
    assert [trade.holding_minutes for trade in result.trades] == [5, 5, 2]
    assert [trade.exit_reason for trade in result.trades] == [
        "timeout",
        "timeout",
        "terminal_liquidation",
    ]
    assert result.valid_idle_minutes == 0
    assert all(
        current.entry_open_index == previous.exit_open_index
        for previous, current in zip(result.trades[:-1], result.trades[1:], strict=True)
    )


def test_exit_target_known_next_open_and_future_does_not_change_state() -> None:
    opens, highs, lows, closes, _ = _prices(80)
    opens[1, 0] = 100.0
    opens[2:7, 0] = [100.1, 100.2, 101.0, 100.3, 100.4]
    highs[:, 0] = np.maximum(opens[:, 0], closes[:, 0]) * 1.0005
    lows[:, 0] = np.minimum(opens[:, 0], closes[:, 0]) * 0.9995
    first = build_exit_samples(
        opens,
        highs,
        lows,
        closes,
        np.asarray([0]),
        np.full(PAIR_COUNT, 100.0),
        elapsed_grid=(1,),
        acceptable_tolerance_bps=0.0,
    )

    row = int(np.flatnonzero(first.elapsed_minutes == 1)[0])
    assert np.flatnonzero(first.acceptable_remaining_mask[row]).tolist() == [2]
    original_position = first.position_features[row].copy()
    opens[4, 0] = 99.0
    highs[4, 0] = max(opens[4, 0], closes[4, 0]) * 1.0005
    lows[4, 0] = min(opens[4, 0], closes[4, 0]) * 0.9995
    second = build_exit_samples(
        opens,
        highs,
        lows,
        closes,
        np.asarray([0]),
        np.full(PAIR_COUNT, 100.0),
        elapsed_grid=(1,),
        acceptable_tolerance_bps=0.0,
    )
    np.testing.assert_array_equal(original_position, second.position_features[row])
    assert not np.array_equal(
        first.acceptable_remaining_mask[row],
        second.acceptable_remaining_mask[row],
    )


def test_minute_grid_gap_is_rejected() -> None:
    opens, *_ = _prices()
    timestamps = np.arange(len(opens), dtype=np.int64) * 60_000_000_000
    timestamps[20:] += 60_000_000_000

    with pytest.raises(ValueError, match="continuous"):
        build_entry_targets(opens, np.asarray([0]), timestamps_ns=timestamps)


def test_exit_loss_rejects_acceptable_but_infeasible_time() -> None:
    output = {
        "sell_logit": torch.zeros(1),
        "remaining_logits": torch.zeros((1, MAXIMUM_TIMEOUT_MINUTES)),
        "best_net_bps": torch.zeros(1),
    }
    acceptable = torch.zeros((1, MAXIMUM_TIMEOUT_MINUTES), dtype=torch.bool)
    acceptable[0, 5] = True
    feasible = torch.zeros_like(acceptable)
    feasible[0, :2] = True

    with pytest.raises(ValueError, match="must be feasible"):
        forced_exit_loss(output, acceptable, feasible, torch.zeros(1))


def test_replay_masks_impossible_remaining_time_and_supports_configured_fee() -> None:
    rows = 12
    opens, highs, lows, closes, _ = _prices(rows)
    config = ForcedEntryExitModelConfig(context_size=8, pair_hidden=8, exit_hidden=12)
    exit_model = ForcedExitModel(config)
    with torch.no_grad():
        for parameter in exit_model.parameters():
            parameter.zero_()
        exit_model.sell_head.bias.fill_(-100.0)
        exit_model.remaining_head.bias[59] = 100.0
    scores = np.zeros((rows, PAIR_COUNT, len(DEFAULT_TIMEOUTS)), dtype=np.float32)
    scores[:, 0, 0] = 1.0
    contexts = np.zeros((rows, PAIR_COUNT, config.context_size), dtype=np.float32)

    result = replay_forced_policy(
        scores,
        contexts,
        exit_model,
        opens,
        highs,
        lows,
        closes,
        np.full(PAIR_COUNT, 100.0),
        start_open_index=1,
        end_open_index=6,
        sell_probability_threshold=0.5,
        round_trip_cost_bps=31.0,
    )

    result.validate()
    assert result.round_trip_cost_bps == 31.0
    assert all(
        0 <= trade.predicted_remaining_minutes < trade.timeout_minutes
        for trade in result.trades
    )
    assert all(trade.gross_bps - trade.net_bps == pytest.approx(31.0) for trade in result.trades)

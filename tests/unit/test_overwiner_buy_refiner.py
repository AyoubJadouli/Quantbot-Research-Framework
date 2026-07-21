from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from quantbot.ml.overwiner_buy_refiner import (
    BUY_REFINER_INPUT_COUNT,
    ONE_DAY_NS,
    BuyPrecisionRefiner,
    BuyRefinerConfig,
    BuyRefinerDataset,
    build_buy_refiner_features,
    build_precision_frontier,
    initial_class_balanced_weights,
    select_precision_frontier_row,
    update_hard_negative_multipliers,
    weighted_refiner_loss,
    wilson_lower_bound,
)
from quantbot.ml.overwiner_forced_entry_exit import (
    DEFAULT_TIMEOUTS,
    MARKET_INPUT_COUNT,
    PAIR_COUNT,
)


def _dataset(
    profitable: np.ndarray | None = None,
    net_bps: np.ndarray | None = None,
    entry_time_ns: np.ndarray | None = None,
) -> BuyRefinerDataset:
    labels = np.asarray(
        [True, False, True, False] if profitable is None else profitable,
        dtype=bool,
    )
    rows = len(labels)
    returns = np.asarray(
        [20.0, -30.0, 40.0, -50.0] if net_bps is None else net_bps,
        dtype=np.float32,
    )
    timestamps = np.asarray(
        np.arange(rows, dtype=np.int64) * ONE_DAY_NS
        if entry_time_ns is None
        else entry_time_ns,
        dtype=np.int64,
    )
    return BuyRefinerDataset(
        features=np.arange(rows * BUY_REFINER_INPUT_COUNT, dtype=np.float32).reshape(
            rows, BUY_REFINER_INPUT_COUNT
        ),
        profitable=labels,
        net_bps=returns,
        entry_time_ns=timestamps,
    )


def test_feature_schema_maps_pair_timeout_and_score_coordinates() -> None:
    rows = 2
    market = (
        np.arange(rows * PAIR_COUNT * MARKET_INPUT_COUNT, dtype=np.float32).reshape(
            rows, PAIR_COUNT, MARKET_INPUT_COUNT
        )
        / 10.0
    )
    scores = (
        np.arange(rows * PAIR_COUNT * len(DEFAULT_TIMEOUTS), dtype=np.float32).reshape(
            rows, PAIR_COUNT, len(DEFAULT_TIMEOUTS)
        )
        * 10.0
    )
    pair = np.asarray([2, 7], dtype=np.int64)
    timeout = np.asarray([30, 5], dtype=np.int64)

    features = build_buy_refiner_features(market, scores, pair, timeout)

    assert features.shape == (rows, BUY_REFINER_INPUT_COUNT)
    assert features.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(features[:, :MARKET_INPUT_COUNT], market[np.arange(rows), pair])

    mean_start = MARKET_INPUT_COUNT
    std_start = 2 * MARKET_INPUT_COUNT
    score_start = 3 * MARKET_INPUT_COUNT
    pair_start = score_start + PAIR_COUNT * len(DEFAULT_TIMEOUTS)
    timeout_start = pair_start + PAIR_COUNT
    summary_start = timeout_start + len(DEFAULT_TIMEOUTS)
    np.testing.assert_allclose(
        features[:, mean_start:std_start],
        market.mean(axis=1, dtype=np.float32),
    )
    np.testing.assert_allclose(
        features[:, std_start:score_start],
        market.std(axis=1, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        features[:, score_start:pair_start],
        scores.reshape(rows, -1) / 100.0,
    )
    np.testing.assert_array_equal(features[0, pair_start:timeout_start], np.eye(PAIR_COUNT)[2])
    np.testing.assert_array_equal(
        features[0, timeout_start:summary_start],
        np.eye(len(DEFAULT_TIMEOUTS))[2],
    )

    action = 2 * len(DEFAULT_TIMEOUTS) + 2
    flat_scores = scores[0].reshape(-1)
    expected_summary = np.asarray(
        [
            flat_scores[action],
            np.sort(flat_scores)[-1] - np.sort(flat_scores)[-2],
            flat_scores.mean(),
            flat_scores.std(),
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(features[0, summary_start:], expected_summary / 100.0)


def test_feature_assembly_is_invariant_to_mutating_a_later_row() -> None:
    rng = np.random.default_rng(9)
    market = rng.normal(size=(2, PAIR_COUNT, MARKET_INPUT_COUNT)).astype(np.float32)
    scores = rng.normal(size=(2, PAIR_COUNT, len(DEFAULT_TIMEOUTS))).astype(np.float32)
    pair = np.asarray([1, 8], dtype=np.int64)
    timeout = np.asarray([15, 60], dtype=np.int64)
    original = build_buy_refiner_features(market, scores, pair, timeout)

    changed_market = market.copy()
    changed_scores = scores.copy()
    changed_market[1] += 1_000.0
    changed_scores[1] -= 1_000.0
    changed = build_buy_refiner_features(changed_market, changed_scores, pair, timeout)

    np.testing.assert_array_equal(original[0], changed[0])
    assert not np.array_equal(original[1], changed[1])


def test_model_output_backpropagation_and_eval_batch_independence() -> None:
    model = BuyPrecisionRefiner(
        BuyRefinerConfig(hidden_size=16, bottleneck_size=8, dropout=0.20)
    )
    features = torch.randn((3, BUY_REFINER_INPUT_COUNT), dtype=torch.float32)
    model.eval()

    logits = model(features)
    logits.sum().backward()

    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)
    assert any(
        bool(torch.count_nonzero(gradient))
        for gradient in gradients
        if gradient is not None
    )

    first_alone = model(features[:1]).detach()[0]
    changed_batch = features.clone()
    changed_batch[1:] += 10_000.0
    first_in_changed_batch = model(changed_batch).detach()[0]
    torch.testing.assert_close(first_alone, first_in_changed_batch)


def test_dataset_validation_accepts_valid_data_and_rejects_schema_failures() -> None:
    valid = _dataset()
    valid.validate()

    with pytest.raises(ValueError, match="shape"):
        replace(valid, features=valid.features[:, :-1]).validate()
    with pytest.raises(ValueError, match="float32"):
        replace(valid, features=valid.features.astype(np.float64)).validate()
    with pytest.raises(ValueError, match="both outcome classes"):
        replace(valid, profitable=np.ones(len(valid.features), dtype=bool)).validate()
    with pytest.raises(ValueError, match="chronological"):
        replace(valid, entry_time_ns=valid.entry_time_ns[::-1].copy()).validate()
    invalid_returns = valid.net_bps.copy()
    invalid_returns[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        replace(valid, net_bps=invalid_returns).validate()


def test_initial_weights_balance_total_class_mass() -> None:
    labels = np.asarray([True, False, False, False], dtype=bool)

    weights = initial_class_balanced_weights(labels)

    np.testing.assert_allclose(weights, [2.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0])
    assert float(weights[labels].sum()) == pytest.approx(float(weights[~labels].sum()))
    assert float(weights.mean()) == pytest.approx(1.0)


def test_hard_negative_weights_only_increase_false_positives_and_respect_cap() -> None:
    labels = np.asarray([True, False, False, True], dtype=bool)
    probabilities = np.asarray([0.99, 0.80, 0.49, 0.95], dtype=np.float64)
    initial = np.ones(4, dtype=np.float32)

    first, first_hard = update_hard_negative_multipliers(
        probabilities,
        labels,
        initial,
        threshold=0.50,
        factor=3.0,
        maximum=4.0,
    )
    second, second_hard = update_hard_negative_multipliers(
        probabilities,
        labels,
        first,
        threshold=0.50,
        factor=3.0,
        maximum=4.0,
    )

    np.testing.assert_array_equal(first_hard, [False, True, False, False])
    np.testing.assert_array_equal(second_hard, first_hard)
    np.testing.assert_array_equal(first, [1.0, 3.0, 1.0, 1.0])
    np.testing.assert_array_equal(second, [1.0, 4.0, 1.0, 1.0])


def test_weighted_loss_matches_manual_weighted_binary_cross_entropy() -> None:
    logits = torch.tensor([-1.0, 0.5, 2.0], dtype=torch.float32, requires_grad=True)
    labels = torch.tensor([False, True, False])
    weights = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32)

    actual = weighted_refiner_loss(logits, labels, weights)
    component = F.binary_cross_entropy_with_logits(
        logits,
        labels.to(torch.float32),
        reduction="none",
    )
    expected = (component * weights).sum() / weights.sum()
    actual.backward()  # type: ignore[no-untyped-call]

    torch.testing.assert_close(actual.detach(), expected.detach())
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_wilson_lower_bound_handles_empty_perfect_and_monotone_cases() -> None:
    assert wilson_lower_bound(0, 0) == 0.0
    assert wilson_lower_bound(0, 10) == pytest.approx(0.0)
    assert wilson_lower_bound(10, 10) == pytest.approx(0.7224672, rel=1e-6)
    assert wilson_lower_bound(8, 10) > wilson_lower_bound(7, 10)
    assert wilson_lower_bound(100, 100) > wilson_lower_bound(10, 10)
    with pytest.raises(ValueError, match="invalid"):
        wilson_lower_bound(11, 10)


def test_frontier_requires_support_and_selects_profitable_precision_row() -> None:
    profitable = np.asarray([True, False] * 4, dtype=bool)
    net_bps = np.asarray([50.0, -200.0, 40.0, -100.0, 30.0, -50.0, 20.0, -20.0])
    entry_time_ns = np.repeat(np.arange(4, dtype=np.int64), 2) * ONE_DAY_NS
    dataset = _dataset(profitable, net_bps, entry_time_ns)
    probabilities = np.asarray([0.99, 0.10, 0.95, 0.20, 0.90, 0.30, 0.85, 0.80])

    frontier = build_precision_frontier(
        probabilities,
        dataset,
        thresholds=(0.50, 0.85, 0.90),
        minimum_trades=4,
        minimum_active_days=4,
    )
    selected, supported = select_precision_frontier_row(frontier)

    assert [(row.threshold, row.trades, row.active_days) for row in frontier] == [
        (0.50, 5, 4),
        (0.85, 4, 4),
        (0.90, 3, 3),
    ]
    assert frontier[0].profitable
    assert frontier[1].precision == 1.0
    assert frontier[1].recall == 1.0
    assert frontier[1].profitable
    assert not frontier[2].eligible_count_days
    assert selected.threshold == 0.85
    assert supported


def test_frontier_selects_least_loss_only_among_supported_rows() -> None:
    profitable = np.asarray([True, False] * 4, dtype=bool)
    net_bps = np.asarray([10.0, -20.0, 10.0, -20.0, -100.0, -100.0, -100.0, -100.0])
    dataset = _dataset(profitable, net_bps)
    probabilities = np.asarray([0.99, 0.98, 0.97, 0.96, 0.80, 0.70, 0.60, 0.50])

    frontier = build_precision_frontier(
        probabilities,
        dataset,
        thresholds=(0.50, 0.90, 0.99),
        minimum_trades=4,
        minimum_active_days=4,
    )
    selected, supported = select_precision_frontier_row(frontier)

    assert selected.threshold == 0.90
    assert selected.eligible_count_days
    assert not selected.profitable
    assert not supported


def test_frontier_rejects_fallback_below_the_minimum_support_contract() -> None:
    profitable = np.asarray([True, False] * 4, dtype=bool)
    net_bps = np.asarray([10.0, -100.0] * 4, dtype=np.float32)
    dataset = _dataset(profitable, net_bps)
    probabilities = np.full(8, 0.90, dtype=np.float64)

    frontier = build_precision_frontier(
        probabilities,
        dataset,
        thresholds=(0.50, 1.00),
        minimum_trades=20,
        minimum_active_days=10,
    )
    assert all(not row.eligible_count_days for row in frontier)
    with pytest.raises(ValueError, match="minimum support"):
        select_precision_frontier_row(frontier)

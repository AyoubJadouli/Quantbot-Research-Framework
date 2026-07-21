from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from quantbot.ml.overwiner_model import (
    EXIT_HORIZONS_MINUTES,
    QUANTILE_LEVELS,
    OverWinerModelConfig,
    OverWinerSequenceModel,
)
from quantbot.ml.overwiner_timing import (
    ACCEPTABLE_ACTION_SENTINEL,
    CONDITIONAL_ACTION_COUNT,
    OverWinerTimingHead,
    PairConstantTimingBaseline,
    acceptable_set_probability,
    compute_timing_metrics,
    factorized_timing_set_loss,
    timing_hurdle_probabilities,
)


def _zero_outputs(
    *,
    batch: int = 1,
    time: int = 1,
    action_count: int = 4,
    requires_grad: bool = False,
) -> dict[str, torch.Tensor]:
    return {
        "opportunity_logits": torch.zeros(
            batch, time, 10, requires_grad=requires_grad
        ),
        "conditional_action_logits": torch.zeros(
            batch,
            time,
            10,
            action_count,
            requires_grad=requires_grad,
        ),
    }


def _empty_ids(*, batch: int = 1, time: int = 1, slots: int = 3) -> torch.Tensor:
    return torch.full(
        (batch, time, 10, slots),
        ACCEPTABLE_ACTION_SENTINEL,
        dtype=torch.uint8,
    )


def test_linear_timing_head_shapes_and_probabilities_are_coherent() -> None:
    head = OverWinerTimingHead(8)
    outputs = head(torch.randn(2, 3, 10, 8))

    assert outputs["opportunity_logits"].shape == (2, 3, 10)
    assert outputs["conditional_action_logits"].shape == (
        2,
        3,
        10,
        CONDITIONAL_ACTION_COUNT,
    )
    probabilities = timing_hurdle_probabilities(outputs)
    torch.testing.assert_close(
        probabilities["p_actions"].sum(dim=-1),
        probabilities["p_opportunity"],
    )
    torch.testing.assert_close(
        probabilities["p_no_opportunity"] + probabilities["p_actions"].sum(dim=-1),
        torch.ones(2, 3, 10),
    )
    torch.testing.assert_close(
        probabilities["conditional_action_probability"].sum(dim=-1),
        torch.ones(2, 3, 10),
    )


def test_factorized_loss_matches_empty_and_nonempty_analytic_values() -> None:
    outputs = _zero_outputs(requires_grad=True)
    valid = torch.ones(1, 1, 10, dtype=torch.bool)

    empty_loss, empty_parts = factorized_timing_set_loss(
        outputs,
        _empty_ids(),
        valid,
    )
    assert empty_loss.item() == pytest.approx(math.log(2.0))
    assert empty_parts["occurrence_bce"] == pytest.approx(math.log(2.0))
    assert empty_parts["conditional_set_nll"] == pytest.approx(0.0)

    two_action_ids = _empty_ids()
    two_action_ids[..., 0] = 1
    two_action_ids[..., 1] = 3
    nonempty_loss, nonempty_parts = factorized_timing_set_loss(
        outputs,
        two_action_ids,
        valid,
    )
    assert nonempty_loss.item() == pytest.approx(math.log(2.0) + math.log(2.0))
    assert nonempty_parts["conditional_set_nll"] == pytest.approx(math.log(2.0))

    target_mass = acceptable_set_probability(outputs, two_action_ids)
    torch.testing.assert_close(target_mass, torch.full((1, 1, 10), 0.25))


def test_final_action_id_is_not_overwritten_by_trailing_sentinels() -> None:
    outputs = _zero_outputs(action_count=CONDITIONAL_ACTION_COUNT)
    ids = torch.full(
        (1, 1, 10, 6),
        ACCEPTABLE_ACTION_SENTINEL,
        dtype=torch.uint8,
    )
    ids[..., :4] = torch.tensor([137, 138, 139, 140], dtype=torch.uint8)
    valid = torch.ones(1, 1, 10, dtype=torch.bool)

    probability = acceptable_set_probability(outputs, ids)
    loss, parts = factorized_timing_set_loss(outputs, ids, valid)

    expected_mass = 0.5 * 4.0 / CONDITIONAL_ACTION_COUNT
    torch.testing.assert_close(
        probability,
        torch.full((1, 1, 10), expected_mass),
    )
    assert loss.item() == pytest.approx(-math.log(expected_mass))
    assert parts["conditional_set_nll"] == pytest.approx(
        math.log(CONDITIONAL_ACTION_COUNT / 4.0)
    )


def test_factorized_loss_masks_invalid_target_rows_and_has_finite_gradients() -> None:
    outputs = {
        "opportunity_logits": torch.tensor(
            [[[0.0] * 10, [-100.0] * 10]], requires_grad=True
        ),
        "conditional_action_logits": torch.zeros(1, 2, 10, 4, requires_grad=True),
    }
    ids = _empty_ids(time=2)
    ids[:, 0, :, 0] = 1
    valid = torch.zeros(1, 2, 10, dtype=torch.bool)
    valid[:, 0] = True

    loss, parts = factorized_timing_set_loss(outputs, ids, valid)
    loss.backward()  # type: ignore[no-untyped-call]

    assert loss.item() == pytest.approx(math.log(2.0) + math.log(4.0))
    assert parts["valid_rows"] == pytest.approx(10.0)
    opportunity_grad = outputs["opportunity_logits"].grad
    action_grad = outputs["conditional_action_logits"].grad
    assert opportunity_grad is not None and torch.isfinite(opportunity_grad).all()
    assert action_grad is not None and torch.isfinite(action_grad).all()


def test_factorized_loss_extreme_logits_remain_finite() -> None:
    opportunity = torch.empty(1, 1, 10).uniform_(-100.0, 100.0).requires_grad_()
    actions = torch.empty(1, 1, 10, 4).uniform_(-100.0, 100.0).requires_grad_()
    outputs = {
        "opportunity_logits": opportunity,
        "conditional_action_logits": actions,
    }
    ids = _empty_ids()
    ids[..., 0] = 2

    loss, _ = factorized_timing_set_loss(
        outputs,
        ids,
        torch.ones(1, 1, 10, dtype=torch.bool),
    )
    loss.backward()  # type: ignore[no-untyped-call]

    assert torch.isfinite(loss)
    assert opportunity.grad is not None and torch.isfinite(opportunity.grad).all()
    assert actions.grad is not None and torch.isfinite(actions.grad).all()


@pytest.mark.parametrize(
    ("bad_ids", "message"),
    [
        (torch.zeros(1, 1, 10, 3, dtype=torch.uint8), r"\[1, action_count\]"),
        (torch.full((1, 1, 10, 3), 5, dtype=torch.uint8), r"\[1, action_count\]"),
        (
            torch.tensor([[[[1, 255, 2]] * 10]], dtype=torch.uint8),
            "sentinel 255 may only appear",
        ),
        (
            torch.tensor([[[[1, 1, 255]] * 10]], dtype=torch.uint8),
            "strictly increasing and unique",
        ),
        (
            torch.tensor([[[[2, 1, 255]] * 10]], dtype=torch.uint8),
            "strictly increasing and unique",
        ),
    ],
)
def test_loss_rejects_malformed_compact_action_ids(
    bad_ids: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        factorized_timing_set_loss(
            _zero_outputs(),
            bad_ids,
            torch.ones(1, 1, 10, dtype=torch.bool),
        )


def test_loss_rejects_malformed_masks_and_noninteger_ids() -> None:
    outputs = _zero_outputs()
    ids = _empty_ids()
    valid = torch.ones(1, 1, 10, dtype=torch.bool)

    with pytest.raises(TypeError, match="integer dtype"):
        factorized_timing_set_loss(outputs, ids.to(torch.float32), valid)
    with pytest.raises(TypeError, match="bool dtype"):
        factorized_timing_set_loss(outputs, ids, valid.to(torch.int64))
    with pytest.raises(ValueError, match="shape"):
        factorized_timing_set_loss(outputs, ids, valid[..., :9])
    with pytest.raises(ValueError, match="no valid target rows"):
        factorized_timing_set_loss(outputs, ids, torch.zeros_like(valid))

    invalid_label_ids = _empty_ids(time=2)
    invalid_label_ids[:, 1, :, 0] = 1
    partly_valid = torch.zeros(1, 2, 10, dtype=torch.bool)
    partly_valid[:, 0] = True
    with pytest.raises(ValueError, match="invalid target rows"):
        factorized_timing_set_loss(
            _zero_outputs(time=2),
            invalid_label_ids,
            partly_valid,
        )


def test_pair_constant_baseline_is_trainable_under_identical_loss() -> None:
    baseline = PairConstantTimingBaseline(action_count=4)
    reference = torch.ones(2, 3, 10, dtype=torch.bool)
    outputs = baseline(reference)
    ids = _empty_ids(batch=2, time=3)
    ids[:, :, ::2, 0] = 2

    loss, _ = factorized_timing_set_loss(outputs, ids, reference)
    loss.backward()  # type: ignore[no-untyped-call]

    assert outputs["opportunity_logits"].shape == (2, 3, 10)
    assert outputs["conditional_action_logits"].shape == (2, 3, 10, 4)
    assert baseline.opportunity_logits.grad is not None
    assert baseline.conditional_action_logits.grad is not None
    assert torch.isfinite(baseline.opportunity_logits.grad).all()
    assert torch.isfinite(baseline.conditional_action_logits.grad).all()


def test_metrics_report_proper_set_and_occurrence_scores() -> None:
    outputs = _zero_outputs(action_count=4)
    ids = _empty_ids()
    ids[..., 0] = 1
    ids[..., 1] = 2
    valid = torch.ones(1, 1, 10, dtype=torch.bool)

    metrics = compute_timing_metrics(outputs, ids, valid, calibration_bins=5)

    assert metrics.valid_count == 10
    assert metrics.nonempty_count == 10
    assert metrics.joint_set_nll == pytest.approx(math.log(4.0))
    assert metrics.opportunity_brier == pytest.approx(0.25)
    assert metrics.opportunity_log_loss == pytest.approx(math.log(2.0))
    assert metrics.opportunity_ece == pytest.approx(0.5)
    assert metrics.conditional_set_nll == pytest.approx(math.log(2.0))
    assert metrics.acceptable_set_probability == pytest.approx(0.25)
    assert 0.0 <= metrics.top1_intersection_rate <= metrics.top3_intersection_rate <= 1.0


def test_frozen_causal_representation_and_head_ignore_future_changes() -> None:
    encoder = OverWinerSequenceModel(
        OverWinerModelConfig(
            pair_embedding_size=4,
            hidden_size=12,
            head_size=16,
            dropout=0.0,
        )
    ).eval()
    encoder.requires_grad_(False)
    head = OverWinerTimingHead(16, action_count=4).eval()
    original = torch.randn(1, 8, 10, 44)
    changed = original.clone()
    changed[:, 5:] = torch.randn_like(changed[:, 5:]) * 100.0

    with torch.no_grad():
        first_representation, _ = encoder.pair_representation(original)
        second_representation, _ = encoder.pair_representation(changed)
        first = head(first_representation)
        second = head(second_representation)

    torch.testing.assert_close(first_representation[:, :5], second_representation[:, :5])
    for name in first:
        torch.testing.assert_close(first[name][:, :5], second[name][:, :5])

    train_representation, _ = encoder.pair_representation(original)
    outputs = head(train_representation)
    ids = _empty_ids(time=8)
    ids[..., 0] = 2
    loss, _ = factorized_timing_set_loss(
        outputs,
        ids,
        torch.ones(1, 8, 10, dtype=torch.bool),
    )
    loss.backward()  # type: ignore[no-untyped-call]
    assert all(parameter.grad is None for parameter in encoder.parameters())
    assert all(parameter.grad is not None for parameter in head.parameters())


def test_legacy_checkpoint_round_trip_and_public_representation_match_forward() -> None:
    config = OverWinerModelConfig(
        pair_embedding_size=4,
        hidden_size=12,
        head_size=16,
        dropout=0.0,
    )
    original = OverWinerSequenceModel(config).eval()
    checkpoint = {name: value.detach().clone() for name, value in original.state_dict().items()}
    restored = OverWinerSequenceModel(config).eval()
    result = restored.load_state_dict(checkpoint, strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys
    assert set(restored.state_dict()) == set(checkpoint)
    assert not any("timing" in name for name in checkpoint)

    features = torch.randn(1, 5, 10, 44)
    with torch.no_grad():
        expected, _ = original(features)
        actual, _ = restored(features)
        representation, _ = restored.pair_representation(features)

        # This is the exact pre-refactor forward path. Keeping it explicit here
        # proves that publishing pair_representation did not alter legacy math.
        pair_ids = torch.arange(10, device=features.device)
        tokens = restored.market_projection(features)
        tokens = restored.market_norm(tokens)
        tokens = F.gelu(tokens + restored.pair_embedding(pair_ids)[None, None, :, :])
        cross = restored.cross_projection(tokens.reshape(1, 5, -1))
        temporal, _ = restored._recurrent_forward(cross, None)
        expanded = temporal[:, :, None, :].expand(-1, -1, 10, -1)
        legacy_representation = restored.pair_head(torch.cat([expanded, tokens], dim=-1))
        raw_quantiles = restored.quantile_head(legacy_representation).reshape(
            1,
            5,
            10,
            len(EXIT_HORIZONS_MINUTES),
            len(QUANTILE_LEVELS),
        )
        base = raw_quantiles[..., :1]
        legacy_outputs = {
            "mean_net": restored.mean_head(legacy_representation),
            "net_quantiles": torch.cat(
                [
                    base,
                    base + torch.cumsum(F.softplus(raw_quantiles[..., 1:]), dim=-1),
                ],
                dim=-1,
            ),
            "positive_logits": restored.positive_head(legacy_representation),
            "goal30_logits": restored.goal_head(legacy_representation),
        }

    for name in expected:
        torch.testing.assert_close(expected[name], actual[name], rtol=0.0, atol=0.0)
        torch.testing.assert_close(actual[name], legacy_outputs[name], rtol=0.0, atol=0.0)
    torch.testing.assert_close(representation, legacy_representation, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual["mean_net"], restored.mean_head(representation))
    torch.testing.assert_close(
        actual["positive_logits"],
        restored.positive_head(representation),
    )
    torch.testing.assert_close(actual["goal30_logits"], restored.goal_head(representation))


@pytest.mark.parametrize("size", [0, -1])
def test_timing_modules_reject_invalid_dimensions(size: int) -> None:
    with pytest.raises(ValueError):
        OverWinerTimingHead(size)
    with pytest.raises(ValueError):
        PairConstantTimingBaseline(action_count=size)

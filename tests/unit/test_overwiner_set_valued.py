from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest
import torch

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_opportunity_surface import (
    OpportunitySurfaceSchema,
    SetValuedOpportunityTargets,
    build_opportunity_surface_targets,
    extract_near_optimal_opportunity_points,
)
from quantbot.ml.overwiner_set_valued import (
    EncodedAcceptableActions,
    OpportunityActionVocabulary,
    encode_acceptable_action_masks,
    set_valued_categorical_nll,
)


def _targets() -> tuple[OpportunitySurfaceSchema, SetValuedOpportunityTargets]:
    rows = 8
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float64)
    closes = opens.copy()
    closes[2, 0] = 100.5
    closes[3, 0] = 100.45
    availability = np.ones_like(opens, dtype=bool)
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS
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
    return schema, extract_near_optimal_opportunity_points(surface)


def test_vocabulary_is_deterministic_and_deduplicates_hold_jitter_points() -> None:
    schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0,),
        holding_minutes=(2, 3),
        exit_jitters_minutes=(0, 1),
        extra_friction_bps=(0.0,),
    )

    vocabulary = OpportunityActionVocabulary.from_schema(schema)

    assert vocabulary.no_opportunity_index == 0
    assert vocabulary.action_points == ((0, 2), (0, 3), (0, 4))
    assert vocabulary.action_count == 4
    assert vocabulary.point_for_index(0) is None
    assert vocabulary.index_for_point(0, 3) == 2
    assert vocabulary.point_for_index(2) == (0, 3)
    assert vocabulary.metadata()["authority"] == "per_pair_training_target_no_pair_selection"

    with pytest.raises(ValueError, match="deterministic distinct-point"):
        OpportunityActionVocabulary(
            surface_schema=schema,
            action_points=((0, 2), (0, 3), (0, 3)),
        )


def test_encoder_activates_all_retained_points_and_no_opportunity_for_empty_sets() -> None:
    schema, targets = _targets()
    vocabulary = OpportunityActionVocabulary.from_schema(schema)

    encoded = encode_acceptable_action_masks(targets, vocabulary=vocabulary)

    point2 = vocabulary.index_for_point(0, 2)
    point3 = vocabulary.index_for_point(0, 3)
    assert encoded.retained_point_counts[0, 0] == 2
    assert encoded.acceptable_action_mask[0, 0].sum() == 2
    assert encoded.acceptable_action_mask[0, 0, point2]
    assert encoded.acceptable_action_mask[0, 0, point3]
    assert not encoded.acceptable_action_mask[0, 0, vocabulary.no_opportunity_index]
    assert encoded.retained_point_counts[0, 1] == 0
    assert encoded.acceptable_action_mask[0, 1].sum() == 1
    assert encoded.acceptable_action_mask[0, 1, vocabulary.no_opportunity_index]
    assert encoded.as_torch().dtype == torch.bool


def test_encoder_revalidates_target_masks_and_rejects_schema_mismatch() -> None:
    _, targets = _targets()
    targets.valid_mask[0, 0, 1] = False
    with pytest.raises(ValueError, match="match valid_counts"):
        encode_acceptable_action_masks(targets)

    schema, clean_targets = _targets()
    mismatched_schema = OpportunitySurfaceSchema(
        entry_delays_minutes=(0,),
        holding_minutes=(2,),
        exit_jitters_minutes=(0,),
        extra_friction_bps=(0.0,),
    )
    mismatched_vocabulary = OpportunityActionVocabulary.from_schema(mismatched_schema)
    assert mismatched_vocabulary.surface_schema != schema
    with pytest.raises(ValueError, match="does not match"):
        encode_acceptable_action_masks(
            clean_targets,
            vocabulary=mismatched_vocabulary,
        )


def test_encoded_mask_validation_keeps_no_opportunity_exclusive() -> None:
    _, targets = _targets()
    encoded = encode_acceptable_action_masks(targets)
    encoded.acceptable_action_mask[0, 0, encoded.vocabulary.no_opportunity_index] = True

    with pytest.raises(ValueError, match="cardinality|exclusive"):
        encoded.__post_init__()


def test_set_nll_matches_total_acceptable_probability_and_empty_no_opportunity() -> None:
    probabilities = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    logits = probabilities.log().reshape(1, 1, 4).expand(1, PAIR_COUNT, 4).clone()
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[..., 0] = True
    mask[0, 0] = torch.tensor([False, True, False, True])

    loss = set_valued_categorical_nll(logits, mask, reduction="none")

    assert loss.shape == (1, PAIR_COUNT)
    assert loss[0, 0].item() == pytest.approx(-np.log(0.6))
    assert loss[0, 1].item() == pytest.approx(-np.log(0.1))
    assert set_valued_categorical_nll(logits, mask, reduction="sum").item() == pytest.approx(
        float(loss.sum())
    )


def test_set_nll_has_no_anchor_special_treatment() -> None:
    first = torch.zeros((1, PAIR_COUNT, 4), dtype=torch.float64)
    first[0, 0] = torch.tensor([0.0, 1.0, 4.0, -2.0])
    second = first.clone()
    second[0, 0, 1], second[0, 0, 2] = first[0, 0, 2], first[0, 0, 1]
    mask = torch.zeros_like(first, dtype=torch.bool)
    mask[..., 0] = True
    mask[0, 0] = torch.tensor([False, True, True, False])

    first_loss = set_valued_categorical_nll(first, mask, reduction="none")
    second_loss = set_valued_categorical_nll(second, mask, reduction="none")

    assert first_loss[0, 0].item() == pytest.approx(second_loss[0, 0].item())


def test_set_nll_is_stable_and_has_finite_gradients_for_extreme_logits() -> None:
    logits = torch.linspace(
        -10_000.0,
        10_000.0,
        steps=2 * PAIR_COUNT * 4,
        dtype=torch.float64,
    ).reshape(2, PAIR_COUNT, 4)
    logits.requires_grad_(True)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[..., 0] = True
    mask[0, 0, 0] = False
    mask[0, 0, 1:3] = True

    loss = set_valued_categorical_nll(logits, mask)
    loss.backward()  # type: ignore[no-untyped-call]

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert bool(torch.isfinite(logits.grad).all())


@pytest.mark.parametrize("failure", ["rank", "dtype", "shape", "empty", "nonfinite"])
def test_set_nll_rejects_invalid_shapes_masks_and_logits(failure: str) -> None:
    logits = torch.zeros((1, PAIR_COUNT, 3), dtype=torch.float32)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[..., 0] = True
    if failure == "rank":
        logits = logits[0]
        mask = mask[0]
        match = "shape"
    elif failure == "dtype":
        mask = mask.float()
        match = "bool"
    elif failure == "shape":
        mask = mask[..., :-1]
        match = "exactly match"
    elif failure == "empty":
        mask[0, 2] = False
        match = "at least one"
    else:
        logits[0, 0, 0] = torch.nan
        match = "finite"
    with pytest.raises((TypeError, ValueError), match=match):
        set_valued_categorical_nll(logits, mask)


def test_training_bridge_contains_no_pair_selection_field() -> None:
    names = {
        field.name
        for output_type in (OpportunityActionVocabulary, EncodedAcceptableActions)
        for field in fields(output_type)
    }

    assert not any(token in name for name in names for token in ("winner", "best", "selected"))

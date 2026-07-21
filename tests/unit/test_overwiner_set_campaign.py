from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_set_campaign import (
    ensemble_factorized_probabilities,
    evaluate_expansion_gate,
    evaluate_set_predictions,
    factorized_joint_probabilities,
    make_set_campaign_splits,
    paired_utc_day_bootstrap,
    validate_compact_targets,
    verify_declared_file_hashes,
)


def test_set_campaign_splits_use_full_68_minute_purge() -> None:
    start = np.datetime64("2025-04-01T00:00:00", "ns").astype(np.int64)
    end = np.datetime64("2026-07-01T00:00:00", "ns").astype(np.int64)
    timestamps = np.arange(start, end, ONE_MINUTE_NS, dtype=np.int64)
    base_valid = np.ones((len(timestamps), PAIR_COUNT), dtype=bool)
    set_valid = np.ones_like(base_valid)
    base_valid[-60:] = False
    set_valid[-68:] = False

    splits = make_set_campaign_splits(timestamps, base_valid, set_valid, base_valid.copy())

    assert splits.inner_train.stop == 351_292
    assert splits.december_selection.start == 351_360
    assert splits.december_selection.stop == 395_932
    assert splits.final_train.stop == 395_932
    assert splits.january_corroboration.start == 396_000
    assert splits.january_corroboration.stop == 440_572
    assert splits.consumed_diagnostic.start == 440_640
    assert splits.consumed_diagnostic.stop == 656_572

    with pytest.raises(ValueError, match="at least 68"):
        make_set_campaign_splits(
            timestamps, base_valid, set_valid, base_valid.copy(), purge_minutes=67
        )

    unavailable = base_valid.copy()
    unavailable[100, 0] = False
    with pytest.raises(ValueError, match="incomplete labels"):
        make_set_campaign_splits(timestamps, base_valid, set_valid, unavailable)


def _compact_targets(rows: int = 6) -> tuple[np.ndarray, np.ndarray]:
    indices = np.full((rows, PAIR_COUNT, 6), 255, dtype=np.uint8)
    valid = np.ones((rows, PAIR_COUNT), dtype=bool)
    indices[::2, :, 0] = 1
    indices[::2, :, 1] = 3
    return indices, valid


def test_compact_target_validation_rejects_unsorted_duplicate_and_invalid_ids() -> None:
    indices, valid = _compact_targets()
    validate_compact_targets(indices, valid, action_count=4)

    unsorted = indices.copy()
    unsorted[0, 0, :2] = [3, 1]
    with pytest.raises(ValueError, match="sorted"):
        validate_compact_targets(unsorted, valid, action_count=4)

    duplicate = indices.copy()
    duplicate[0, 0, :2] = [1, 1]
    with pytest.raises(ValueError, match="duplicate"):
        validate_compact_targets(duplicate, valid, action_count=4)

    out_of_vocabulary = indices.copy()
    out_of_vocabulary[0, 0, 0] = 5
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        validate_compact_targets(out_of_vocabulary, valid, action_count=4)


def test_factorized_set_metrics_score_empty_and_multi_action_targets() -> None:
    indices, valid = _compact_targets(rows=2)
    occurrence = np.array(
        [[0.8] * PAIR_COUNT, [0.2] * PAIR_COUNT], dtype=np.float32
    )
    conditional = np.full((2, PAIR_COUNT, 4), 0.1, dtype=np.float32)
    conditional[..., 0] = 0.4
    conditional[..., 2] = 0.4

    evaluation = evaluate_set_predictions(
        occurrence, conditional, indices, valid, calibration_bins=2
    )

    expected_joint_nll = (-np.log(0.8 * 0.8) - np.log(0.8)) / 2.0
    assert evaluation.metrics.valid_pair_rows == 2 * PAIR_COUNT
    assert evaluation.metrics.opportunity_rows == PAIR_COUNT
    assert evaluation.metrics.joint_set_nll == pytest.approx(expected_joint_nll)
    assert evaluation.metrics.conditional_set_nll == pytest.approx(-np.log(0.8))
    assert evaluation.metrics.acceptable_set_mass == pytest.approx(0.8)
    assert evaluation.metrics.top1_intersection_rate == 1.0
    assert evaluation.metrics.top3_intersection_rate == 1.0
    assert np.isnan(evaluation.conditional_nll_by_pair_row[1]).all()


def test_joint_probability_ensemble_averages_full_seed_laws() -> None:
    conditional_a = np.zeros((1, PAIR_COUNT, 2), dtype=np.float32)
    conditional_b = np.zeros_like(conditional_a)
    conditional_a[..., 0] = 1.0
    conditional_b[..., 1] = 1.0
    occurrence_a = np.full((1, PAIR_COUNT), 0.2, dtype=np.float32)
    occurrence_b = np.full((1, PAIR_COUNT), 0.8, dtype=np.float32)

    occurrence, conditional = ensemble_factorized_probabilities(
        [(occurrence_a, conditional_a), (occurrence_b, conditional_b)]
    )
    joint = factorized_joint_probabilities(occurrence, conditional)

    assert occurrence == pytest.approx(np.full_like(occurrence, 0.5))
    assert joint[..., 0] == pytest.approx(np.full((1, PAIR_COUNT), 0.5))
    assert joint[..., 1] == pytest.approx(np.full((1, PAIR_COUNT), 0.1))
    assert joint[..., 2] == pytest.approx(np.full((1, PAIR_COUNT), 0.4))
    assert joint.sum(axis=-1) == pytest.approx(np.ones((1, PAIR_COUNT)))


def test_paired_day_bootstrap_and_gate_require_simultaneous_improvement() -> None:
    days = 8
    rows = days * 3
    timestamps = np.arange(rows, dtype=np.int64) * 8 * 60 * ONE_MINUTE_NS
    indices, valid = _compact_targets(rows)
    baseline_occurrence = np.full((rows, PAIR_COUNT), 0.5, dtype=np.float32)
    candidate_occurrence = np.where(
        (indices != 255).any(axis=-1), 0.8, 0.2
    ).astype(np.float32)
    baseline_conditional = np.full((rows, PAIR_COUNT, 4), 0.25, dtype=np.float32)
    candidate_conditional = np.full((rows, PAIR_COUNT, 4), 0.05, dtype=np.float32)
    candidate_conditional[..., 0] = 0.45
    candidate_conditional[..., 2] = 0.45

    baseline = evaluate_set_predictions(
        baseline_occurrence, baseline_conditional, indices, valid
    )
    candidate = evaluate_set_predictions(
        candidate_occurrence, candidate_conditional, indices, valid
    )
    bootstrap = paired_utc_day_bootstrap(
        timestamps,
        candidate.joint_nll_by_pair_row,
        baseline.joint_nll_by_pair_row,
        valid,
        resamples=500,
        seed=7,
    )
    decision = evaluate_expansion_gate(candidate, baseline, bootstrap)

    assert bootstrap.days == days
    assert bootstrap.upper_delta < 0.0
    assert decision.passed
    assert decision.reasons == ()

    worsened_occurrence = evaluate_set_predictions(
        np.full_like(candidate_occurrence, 0.99),
        candidate_conditional,
        indices,
        valid,
    )
    rejected = evaluate_expansion_gate(worsened_occurrence, baseline, bootstrap)
    assert not rejected.passed
    assert "occurrence_brier_worsened" in rejected.reasons


def test_full_vocabulary_boundary_ids_map_to_zero_based_conditional_positions() -> None:
    indices = np.full((1, PAIR_COUNT, 6), 255, dtype=np.uint8)
    valid = np.ones((1, PAIR_COUNT), dtype=bool)
    indices[0, 0, 0] = 1
    indices[0, 1, 0] = 140
    occurrence = np.full((1, PAIR_COUNT), 0.9, dtype=np.float32)
    conditional = np.full((1, PAIR_COUNT, 140), 1e-6, dtype=np.float32)
    conditional[0, 0, 0] = 1.0
    conditional[0, 1, 139] = 1.0
    conditional /= conditional.sum(axis=-1, keepdims=True)

    evaluation = evaluate_set_predictions(occurrence, conditional, indices, valid)

    assert evaluation.metrics.opportunity_rows == 2
    assert evaluation.metrics.top1_intersection_rate == 1.0


def test_declared_target_hashes_are_verified_fail_closed(tmp_path: Path) -> None:
    root = tmp_path
    target = root / "target_valid.npy"
    target.write_bytes(b"immutable-target")
    expected = hashlib.sha256(b"immutable-target").hexdigest()

    actual = verify_declared_file_hashes(
        root,
        {"target_valid.npy": expected},
        required_paths=("target_valid.npy",),
    )
    assert actual == {"target_valid.npy": expected}

    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_declared_file_hashes(root, {"target_valid.npy": expected})

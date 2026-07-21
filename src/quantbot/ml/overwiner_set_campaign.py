from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT

REQUIRED_SET_PURGE_MINUTES = 68
SET_SENTINEL = 255
ONE_DAY_NS = 24 * 60 * ONE_MINUTE_NS


@dataclass(frozen=True)
class IndexRange:
    start: int
    stop: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop <= self.start:
            raise ValueError("index range must be non-empty and increasing")

    @property
    def rows(self) -> int:
        return self.stop - self.start

    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class SetCampaignSplits:
    inner_train: IndexRange
    december_selection: IndexRange
    final_train: IndexRange
    january_corroboration: IndexRange
    consumed_diagnostic: IndexRange
    purge_minutes: int


@dataclass(frozen=True)
class SetPredictionMetrics:
    valid_pair_rows: int
    opportunity_rows: int
    joint_set_nll: float
    occurrence_brier: float
    occurrence_log_loss: float
    occurrence_ece: float
    conditional_set_nll: float
    acceptable_set_mass: float
    joint_acceptable_mass: float
    top1_intersection_rate: float
    top3_intersection_rate: float


@dataclass(frozen=True)
class SetPredictionEvaluation:
    metrics: SetPredictionMetrics
    joint_nll_by_pair_row: np.ndarray
    conditional_nll_by_pair_row: np.ndarray
    target_has_opportunity: np.ndarray


@dataclass(frozen=True)
class PairedDayBootstrap:
    days: int
    resamples: int
    confidence_level: float
    observed_mean_delta: float
    lower_delta: float
    upper_delta: float


@dataclass(frozen=True)
class ExpansionGateDecision:
    passed: bool
    reasons: tuple[str, ...]
    candidate: SetPredictionMetrics
    baseline: SetPredictionMetrics
    paired_day_bootstrap: PairedDayBootstrap


def _timestamp_ns(value: str) -> int:
    parsed = np.datetime64(value, "ns")
    if bool(np.isnat(parsed)):
        raise ValueError(f"invalid timestamp boundary: {value}")
    return int(parsed.astype(np.int64))


def _index_at(timestamps: np.ndarray, value_ns: int) -> int:
    index = int(np.searchsorted(timestamps, value_ns, side="left"))
    if index >= len(timestamps) or int(timestamps[index]) != value_ns:
        raise ValueError("campaign boundary is absent from the one-minute dataset")
    return index


def make_set_campaign_splits(
    timestamps: np.ndarray,
    base_label_mask: np.ndarray,
    set_target_valid: np.ndarray,
    feature_availability: np.ndarray,
    *,
    december_start: str = "2025-12-01T00:00:00",
    january_start: str = "2026-01-01T00:00:00",
    diagnostic_start: str = "2026-02-01T00:00:00",
    diagnostic_end: str = "2026-07-01T00:00:00",
    purge_minutes: int = REQUIRED_SET_PURGE_MINUTES,
) -> SetCampaignSplits:
    """Create the immutable 68-minute set-target campaign chronology."""

    values = np.asarray(timestamps)
    fixed_valid = np.asarray(base_label_mask)
    set_valid = np.asarray(set_target_valid)
    available = np.asarray(feature_availability)
    expected_mask_shape = (len(values), PAIR_COUNT)
    if values.ndim != 1 or values.dtype != np.dtype("int64"):
        raise ValueError("timestamps must be one-dimensional int64 nanoseconds")
    if len(values) < 2 or bool(np.any(np.diff(values) != ONE_MINUTE_NS)):
        raise ValueError("campaign requires a contiguous one-minute dataset")
    for name, mask in (
        ("base_label_mask", fixed_valid),
        ("set_target_valid", set_valid),
        ("feature_availability", available),
    ):
        if mask.shape != expected_mask_shape or mask.dtype != np.dtype("bool"):
            raise ValueError(f"{name} must have bool shape [time, 10]")
    if purge_minutes < REQUIRED_SET_PURGE_MINUTES:
        raise ValueError(
            f"set-target purge must be at least {REQUIRED_SET_PURGE_MINUTES} minutes"
        )

    december_ns = _timestamp_ns(december_start)
    january_ns = _timestamp_ns(january_start)
    diagnostic_ns = _timestamp_ns(diagnostic_start)
    end_ns = _timestamp_ns(diagnostic_end)
    if not december_ns < january_ns < diagnostic_ns < end_ns:
        raise ValueError("campaign boundaries must be strictly chronological")
    purge_ns = purge_minutes * ONE_MINUTE_NS

    december_index = _index_at(values, december_ns)
    january_index = _index_at(values, january_ns)
    diagnostic_index = _index_at(values, diagnostic_ns)
    end_index = int(np.searchsorted(values, end_ns, side="left"))
    if end_index <= diagnostic_index:
        raise ValueError("consumed diagnostic interval is absent from the dataset")

    inner_stop = int(np.searchsorted(values, december_ns - purge_ns, side="left"))
    december_stop = int(np.searchsorted(values, january_ns - purge_ns, side="left"))
    january_stop = int(np.searchsorted(values, diagnostic_ns - purge_ns, side="left"))

    jointly_valid = np.asarray(
        fixed_valid.all(axis=1) & set_valid.all(axis=1) & available.all(axis=1),
        dtype=bool,
    )
    invalid_tail = np.flatnonzero(~jointly_valid[diagnostic_index:end_index])
    if len(invalid_tail):
        end_index = diagnostic_index + int(invalid_tail[0])

    splits = SetCampaignSplits(
        inner_train=IndexRange(0, inner_stop),
        december_selection=IndexRange(december_index, december_stop),
        final_train=IndexRange(0, december_stop),
        january_corroboration=IndexRange(january_index, january_stop),
        consumed_diagnostic=IndexRange(diagnostic_index, end_index),
        purge_minutes=purge_minutes,
    )
    supervised = (
        splits.inner_train,
        splits.december_selection,
        splits.final_train,
        splits.january_corroboration,
        splits.consumed_diagnostic,
    )
    if any(not bool(jointly_valid[item.start : item.stop].all()) for item in supervised):
        raise ValueError("a supervised campaign interval contains incomplete labels")
    return splits


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_declared_file_hashes(
    root: str | Path,
    declared_hashes: Mapping[str, str],
    *,
    required_paths: Sequence[str] = (),
) -> dict[str, str]:
    """Hash target artifacts and fail closed on missing or mismatched declarations."""

    directory = Path(root)
    normalized = {str(path): str(value).lower() for path, value in declared_hashes.items()}
    missing_declarations = sorted(set(required_paths).difference(normalized))
    if missing_declarations:
        raise ValueError(f"manifest is missing required hashes: {missing_declarations}")
    actual: dict[str, str] = {}
    for relative_path, expected in sorted(normalized.items()):
        if len(expected) != 64 or any(
            character not in "0123456789abcdef" for character in expected
        ):
            raise ValueError(f"invalid SHA-256 declaration for {relative_path}")
        path = directory / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"declared campaign artifact is missing: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"SHA-256 mismatch for {relative_path}")
        actual[relative_path] = observed
    return actual


def validate_compact_targets(
    acceptable_action_indices: np.ndarray,
    target_valid: np.ndarray,
    *,
    action_count: int,
    point_capacity: int = 6,
    sentinel: int = SET_SENTINEL,
) -> None:
    indices = np.asarray(acceptable_action_indices)
    valid = np.asarray(target_valid)
    if action_count < 2 or action_count >= sentinel:
        raise ValueError("action_count must fit below the uint8 sentinel")
    if indices.ndim != 3 or indices.shape[1:] != (PAIR_COUNT, point_capacity):
        raise ValueError("acceptable actions must have shape [time, 10, point_capacity]")
    if indices.dtype != np.dtype("uint8"):
        raise ValueError("acceptable actions must use uint8")
    if valid.shape != indices.shape[:2] or valid.dtype != np.dtype("bool"):
        raise ValueError("target_valid must have bool shape [time, 10]")
    # The immutable compact store uses full-vocabulary IDs 1..A. Conditional
    # timing logits use zero-based positions 0..A-1; conversion happens only at
    # the scoring boundary below.
    malformed = (indices != sentinel) & ((indices < 1) | (indices > action_count))
    if bool(np.any(malformed)):
        raise ValueError("compact target contains an out-of-vocabulary action ID")
    if bool(np.any(~valid[..., None] & (indices != sentinel))):
        raise ValueError("invalid labels must not retain acceptable action IDs")
    sorted_values = np.where(indices == sentinel, sentinel, indices)
    if bool(np.any(np.diff(sorted_values.astype(np.int16), axis=-1) < 0)):
        raise ValueError("compact acceptable action IDs must be canonically sorted")
    for slot in range(1, point_capacity):
        duplicate = (indices[..., slot] != sentinel) & (
            indices[..., slot] == indices[..., slot - 1]
        )
        if bool(np.any(duplicate)):
            raise ValueError("compact target cannot contain duplicate action IDs")


def _validate_factorized_probabilities(
    opportunity_probability: np.ndarray,
    conditional_action_probability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    occurrence = np.asarray(opportunity_probability, dtype=np.float64)
    conditional = np.asarray(conditional_action_probability, dtype=np.float64)
    if occurrence.ndim != 2 or occurrence.shape[1] != PAIR_COUNT:
        raise ValueError("opportunity probability must have shape [time, 10]")
    if conditional.ndim != 3 or conditional.shape[:2] != occurrence.shape:
        raise ValueError("conditional probabilities must have shape [time, 10, action]")
    if conditional.shape[-1] < 2:
        raise ValueError("conditional probabilities require at least two actions")
    if not bool(np.isfinite(occurrence).all()) or bool(
        np.any((occurrence < 0.0) | (occurrence > 1.0))
    ):
        raise ValueError("opportunity probabilities must be finite and in [0, 1]")
    if not bool(np.isfinite(conditional).all()) or bool(np.any(conditional < 0.0)):
        raise ValueError("conditional probabilities must be finite and non-negative")
    totals = conditional.sum(axis=-1)
    if not bool(np.allclose(totals, 1.0, rtol=1e-6, atol=1e-7)):
        raise ValueError("conditional action probabilities must sum to one")
    return occurrence, conditional


def factorized_joint_probabilities(
    opportunity_probability: np.ndarray,
    conditional_action_probability: np.ndarray,
) -> np.ndarray:
    """Return coherent ``[NO_OPPORTUNITY, action...]`` probabilities."""

    occurrence, conditional = _validate_factorized_probabilities(
        opportunity_probability, conditional_action_probability
    )
    joint = np.concatenate(
        ((1.0 - occurrence)[..., None], occurrence[..., None] * conditional), axis=-1
    )
    if not bool(np.allclose(joint.sum(axis=-1), 1.0, rtol=1e-6, atol=1e-7)):
        raise RuntimeError("factorized probabilities lost probability mass")
    return joint.astype(np.float32)


def ensemble_factorized_probabilities(
    prediction_sets: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Average seed-level joint laws, then recover a coherent factorization."""

    if not prediction_sets:
        raise ValueError("at least one timing prediction set is required")
    joint_sum: np.ndarray | None = None
    reference_shape: tuple[int, ...] | None = None
    for occurrence_values, conditional_values in prediction_sets:
        seed_joint = factorized_joint_probabilities(
            occurrence_values, conditional_values
        ).astype(np.float64)
        if reference_shape is None:
            reference_shape = seed_joint.shape
            joint_sum = seed_joint
        else:
            if seed_joint.shape != reference_shape:
                raise ValueError("timing prediction shapes do not match across seeds")
            if joint_sum is None:
                raise RuntimeError("ensemble accumulator was not initialized")
            joint_sum += seed_joint
    if joint_sum is None:
        raise RuntimeError("ensemble accumulator was not initialized")
    joint = joint_sum / len(prediction_sets)
    occurrence = 1.0 - joint[..., 0]
    action_mass = joint[..., 1:]
    action_count = action_mass.shape[-1]
    conditional = np.divide(
        action_mass,
        occurrence[..., None],
        out=np.full_like(action_mass, 1.0 / action_count),
        where=occurrence[..., None] > 1e-12,
    )
    _validate_factorized_probabilities(occurrence, conditional)
    return occurrence.astype(np.float32), conditional.astype(np.float32)


def _occurrence_ece(
    outcomes: np.ndarray, probabilities: np.ndarray, *, bins: int
) -> float:
    if bins < 2:
        raise ValueError("calibration bins must be at least two")
    bin_index = np.minimum((probabilities * bins).astype(np.int64), bins - 1)
    result = 0.0
    for index in range(bins):
        selected = bin_index == index
        if not bool(selected.any()):
            continue
        result += float(np.mean(selected)) * abs(
            float(np.mean(outcomes[selected])) - float(np.mean(probabilities[selected]))
        )
    return result


def evaluate_set_predictions(
    opportunity_probability: np.ndarray,
    conditional_action_probability: np.ndarray,
    acceptable_action_indices: np.ndarray,
    target_valid: np.ndarray,
    *,
    sentinel: int = SET_SENTINEL,
    calibration_bins: int = 10,
) -> SetPredictionEvaluation:
    """Score the proper factorized likelihood and set-intersection diagnostics."""

    occurrence, conditional = _validate_factorized_probabilities(
        opportunity_probability, conditional_action_probability
    )
    indices = np.asarray(acceptable_action_indices)
    valid = np.asarray(target_valid)
    action_count = conditional.shape[-1]
    validate_compact_targets(
        indices,
        valid,
        action_count=action_count,
        point_capacity=indices.shape[-1] if indices.ndim == 3 else 0,
        sentinel=sentinel,
    )
    if indices.shape[:2] != occurrence.shape:
        raise ValueError("predictions and compact targets must align")
    if not bool(valid.any()):
        raise ValueError("set evaluation requires at least one valid target")

    accepted = indices != sentinel
    has_opportunity = accepted.any(axis=-1)
    safe_indices = np.where(accepted, indices.astype(np.int16) - 1, 0).astype(np.int64)
    selected_probability = np.take_along_axis(conditional, safe_indices, axis=-1)
    conditional_mass = np.sum(np.where(accepted, selected_probability, 0.0), axis=-1)
    joint_mass = np.where(
        has_opportunity,
        occurrence * conditional_mass,
        1.0 - occurrence,
    )
    epsilon = np.finfo(np.float64).eps
    joint_nll = np.full(occurrence.shape, np.nan, dtype=np.float64)
    conditional_nll = np.full(occurrence.shape, np.nan, dtype=np.float64)
    joint_nll[valid] = -np.log(np.clip(joint_mass[valid], epsilon, 1.0))
    opportunity_valid = valid & has_opportunity
    conditional_nll[opportunity_valid] = -np.log(
        np.clip(conditional_mass[opportunity_valid], epsilon, 1.0)
    )

    occurrence_target = has_opportunity[valid].astype(np.float64)
    occurrence_forecast = occurrence[valid]
    clipped_occurrence = np.clip(occurrence_forecast, 1e-12, 1.0 - 1e-12)
    occurrence_log_loss = -np.mean(
        occurrence_target * np.log(clipped_occurrence)
        + (1.0 - occurrence_target) * np.log1p(-clipped_occurrence)
    )

    # Convert zero-based conditional positions back to persisted full-vocabulary
    # IDs before comparing with the compact target store.
    top1 = np.argmax(conditional, axis=-1) + 1
    top_k = min(3, action_count)
    top3 = (
        np.argpartition(conditional, kth=action_count - top_k, axis=-1)[..., -top_k:]
        + 1
    )
    top1_hit = np.any((top1[..., None] == indices) & accepted, axis=-1)
    top3_hit = np.any(
        (top3[..., None] == indices[..., None, :])
        & accepted[..., None, :],
        axis=(-2, -1),
    )
    opportunity_count = int(opportunity_valid.sum())
    metrics = SetPredictionMetrics(
        valid_pair_rows=int(valid.sum()),
        opportunity_rows=opportunity_count,
        joint_set_nll=float(np.mean(joint_nll[valid])),
        occurrence_brier=float(np.mean((occurrence_forecast - occurrence_target) ** 2)),
        occurrence_log_loss=float(occurrence_log_loss),
        occurrence_ece=_occurrence_ece(
            occurrence_target, occurrence_forecast, bins=calibration_bins
        ),
        conditional_set_nll=(
            float(np.mean(conditional_nll[opportunity_valid]))
            if opportunity_count
            else float("nan")
        ),
        acceptable_set_mass=(
            float(np.mean(conditional_mass[opportunity_valid]))
            if opportunity_count
            else float("nan")
        ),
        joint_acceptable_mass=float(np.mean(joint_mass[valid])),
        top1_intersection_rate=(
            float(np.mean(top1_hit[opportunity_valid]))
            if opportunity_count
            else float("nan")
        ),
        top3_intersection_rate=(
            float(np.mean(top3_hit[opportunity_valid]))
            if opportunity_count
            else float("nan")
        ),
    )
    return SetPredictionEvaluation(
        metrics=metrics,
        joint_nll_by_pair_row=joint_nll,
        conditional_nll_by_pair_row=conditional_nll,
        target_has_opportunity=has_opportunity,
    )


def paired_utc_day_bootstrap(
    timestamps: np.ndarray,
    candidate_loss: np.ndarray,
    baseline_loss: np.ndarray,
    target_valid: np.ndarray,
    *,
    resamples: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 20260702,
) -> PairedDayBootstrap:
    """Bootstrap paired candidate-minus-baseline means over independent UTC days."""

    values = np.asarray(timestamps)
    candidate = np.asarray(candidate_loss, dtype=np.float64)
    baseline = np.asarray(baseline_loss, dtype=np.float64)
    valid = np.asarray(target_valid)
    if values.ndim != 1 or values.dtype != np.dtype("int64"):
        raise ValueError("timestamps must be one-dimensional int64 nanoseconds")
    expected_shape = (len(values), PAIR_COUNT)
    if candidate.shape != expected_shape or baseline.shape != expected_shape:
        raise ValueError("paired losses must have shape [time, 10]")
    if valid.shape != expected_shape or valid.dtype != np.dtype("bool"):
        raise ValueError("target_valid must have bool shape [time, 10]")
    if resamples < 100:
        raise ValueError("paired bootstrap requires at least 100 resamples")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")
    usable = valid & np.isfinite(candidate) & np.isfinite(baseline)
    if not bool(usable.any()):
        raise ValueError("paired bootstrap contains no aligned finite losses")

    day_ids = values // ONE_DAY_NS
    unique_days = np.unique(day_ids[np.any(usable, axis=1)])
    if len(unique_days) < 2:
        raise ValueError("paired bootstrap requires at least two UTC days")
    daily_delta = np.empty(len(unique_days), dtype=np.float64)
    for index, day in enumerate(unique_days):
        selected = usable & (day_ids == day)[:, None]
        daily_delta[index] = float(np.mean(candidate[selected] - baseline[selected]))
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(daily_delta), size=(resamples, len(daily_delta)))
    bootstrap_means = daily_delta[sampled].mean(axis=1)
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(bootstrap_means, (alpha / 2.0, 1.0 - alpha / 2.0))
    return PairedDayBootstrap(
        days=len(unique_days),
        resamples=resamples,
        confidence_level=confidence_level,
        observed_mean_delta=float(np.mean(daily_delta)),
        lower_delta=float(lower),
        upper_delta=float(upper),
    )


def evaluate_expansion_gate(
    candidate: SetPredictionEvaluation,
    baseline: SetPredictionEvaluation,
    paired_day_bootstrap_result: PairedDayBootstrap,
    *,
    noninferiority_tolerance: float = 0.0,
) -> ExpansionGateDecision:
    """Apply the immutable December/January expansion gate from ExecPlan 0047."""

    if noninferiority_tolerance < 0.0 or not np.isfinite(noninferiority_tolerance):
        raise ValueError("noninferiority_tolerance must be finite and non-negative")
    candidate_metrics = candidate.metrics
    baseline_metrics = baseline.metrics
    if candidate_metrics.valid_pair_rows != baseline_metrics.valid_pair_rows:
        raise ValueError("candidate and baseline must score the same valid targets")
    reasons: list[str] = []
    if paired_day_bootstrap_result.upper_delta >= 0.0:
        reasons.append("paired_day_joint_nll_upper_delta_not_below_zero")
    if (
        candidate_metrics.occurrence_brier
        > baseline_metrics.occurrence_brier + noninferiority_tolerance
    ):
        reasons.append("occurrence_brier_worsened")
    candidate_conditional = candidate_metrics.conditional_set_nll
    baseline_conditional = baseline_metrics.conditional_set_nll
    if not np.isfinite(candidate_conditional) or not np.isfinite(baseline_conditional):
        reasons.append("conditional_set_nll_unavailable")
    elif candidate_conditional > baseline_conditional + noninferiority_tolerance:
        reasons.append("conditional_set_nll_worsened")
    return ExpansionGateDecision(
        passed=not reasons,
        reasons=tuple(reasons),
        candidate=candidate_metrics,
        baseline=baseline_metrics,
        paired_day_bootstrap=paired_day_bootstrap_result,
    )


def dataclass_payload(value: Any) -> Any:
    """Convert campaign dataclasses and NumPy scalars into JSON-safe values."""

    if hasattr(value, "__dataclass_fields__"):
        return {
            name: dataclass_payload(getattr(value, name))
            for name in value.__dataclass_fields__
        }
    if isinstance(value, Mapping):
        return {str(key): dataclass_payload(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [dataclass_payload(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


__all__ = [
    "ExpansionGateDecision",
    "IndexRange",
    "ONE_DAY_NS",
    "PairedDayBootstrap",
    "REQUIRED_SET_PURGE_MINUTES",
    "SET_SENTINEL",
    "SetCampaignSplits",
    "SetPredictionEvaluation",
    "SetPredictionMetrics",
    "dataclass_payload",
    "ensemble_factorized_probabilities",
    "evaluate_expansion_gate",
    "evaluate_set_predictions",
    "factorized_joint_probabilities",
    "make_set_campaign_splits",
    "paired_utc_day_bootstrap",
    "sha256_file",
    "validate_compact_targets",
    "verify_declared_file_hashes",
]

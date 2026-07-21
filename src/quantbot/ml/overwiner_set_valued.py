from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
import torch

from quantbot.ml.overwiner import PAIR_COUNT
from quantbot.ml.overwiner_opportunity_surface import (
    OpportunitySurfaceSchema,
    SetValuedOpportunityTargets,
)

NO_OPPORTUNITY_ACTION = "NO_OPPORTUNITY"
ACTION_VOCABULARY_SCHEMA_VERSION = "overwiner.opportunity-actions.v1"
ACCEPTABLE_ACTION_SCHEMA_VERSION = "overwiner.acceptable-action-mask.v1"


@dataclass(frozen=True)
class OpportunityActionVocabulary:
    """Deterministic per-pair action vocabulary with an explicit empty-set action.

    Index zero is always ``NO_OPPORTUNITY``. Remaining indices are unique
    ``(entry_delay_minutes, actual_exit_offset_minutes)`` points ordered by
    entry delay and then exit offset, both ascending. Different hold/jitter
    cells that represent the same buy/sell timestamps share one action.
    """

    schema_version: ClassVar[str] = ACTION_VOCABULARY_SCHEMA_VERSION
    surface_schema: OpportunitySurfaceSchema
    action_points: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        expected = self._points_from_schema(self.surface_schema)
        if self.action_points != expected:
            raise ValueError(
                "action_points must exactly match the deterministic distinct-point vocabulary"
            )
        if len(set(self.action_points)) != len(self.action_points):
            raise ValueError("action vocabulary cannot contain duplicate points")

    @classmethod
    def from_schema(
        cls, schema: OpportunitySurfaceSchema
    ) -> OpportunityActionVocabulary:
        return cls(surface_schema=schema, action_points=cls._points_from_schema(schema))

    @staticmethod
    def _points_from_schema(schema: OpportunitySurfaceSchema) -> tuple[tuple[int, int], ...]:
        points = {
            (delay, delay + holding + jitter)
            for delay in schema.entry_delays_minutes
            for holding in schema.holding_minutes
            for jitter in schema.exit_jitters_minutes
        }
        return tuple(sorted(points))

    @property
    def no_opportunity_index(self) -> int:
        return 0

    @property
    def action_count(self) -> int:
        return 1 + len(self.action_points)

    def index_for_point(self, entry_delay_minutes: int, exit_offset_minutes: int) -> int:
        identity = (int(entry_delay_minutes), int(exit_offset_minutes))
        try:
            return 1 + self.action_points.index(identity)
        except ValueError as error:
            raise KeyError(f"point {identity} is absent from the action vocabulary") from error

    def point_for_index(self, action_index: int) -> tuple[int, int] | None:
        if action_index == self.no_opportunity_index:
            return None
        if action_index < 1 or action_index >= self.action_count:
            raise IndexError("action index is outside the vocabulary")
        return self.action_points[action_index - 1]

    def metadata(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "no_opportunity_action": NO_OPPORTUNITY_ACTION,
            "no_opportunity_index": self.no_opportunity_index,
            "action_count": self.action_count,
            "point_order": "entry_delay_ascending_then_exit_offset_ascending",
            "point_identity": "entry_delay_and_actual_exit_offset",
            "surface_schema_version": self.surface_schema.schema_version,
            "authority": "per_pair_training_target_no_pair_selection",
        }


@dataclass(frozen=True)
class EncodedAcceptableActions:
    """Boolean action sets aligned to decision rows and all ten pairs."""

    schema_version: ClassVar[str] = ACCEPTABLE_ACTION_SCHEMA_VERSION
    vocabulary: OpportunityActionVocabulary
    decision_indices: np.ndarray
    decision_timestamps_ns: np.ndarray
    retained_point_counts: np.ndarray
    acceptable_action_mask: np.ndarray

    def __post_init__(self) -> None:
        indices = np.asarray(self.decision_indices)
        timestamps = np.asarray(self.decision_timestamps_ns)
        counts = np.asarray(self.retained_point_counts)
        mask = np.asarray(self.acceptable_action_mask)
        rows = len(indices)
        pair_shape = (rows, PAIR_COUNT)
        expected_mask_shape = (*pair_shape, self.vocabulary.action_count)
        if indices.shape != (rows,) or indices.dtype != np.dtype("int64"):
            raise ValueError("decision_indices must be one-dimensional int64")
        if len(indices) > 1 and np.any(np.diff(indices) != 1):
            raise ValueError("decision_indices must be strictly contiguous")
        if timestamps.shape != (rows,) or timestamps.dtype != np.dtype("int64"):
            raise ValueError("decision_timestamps_ns must be int64 and match decisions")
        if counts.shape != pair_shape or counts.dtype != np.dtype("int16"):
            raise ValueError(f"retained_point_counts must have int16 shape {pair_shape}")
        if np.any(counts < 0):
            raise ValueError("retained_point_counts cannot be negative")
        if mask.shape != expected_mask_shape or mask.dtype != np.dtype("bool"):
            raise ValueError(f"acceptable_action_mask must have bool shape {expected_mask_shape}")
        accepted_counts = mask.sum(axis=-1)
        expected_accepted_counts = np.where(counts == 0, 1, counts)
        if not np.array_equal(accepted_counts, expected_accepted_counts):
            raise ValueError("acceptable mask cardinality does not match retained point counts")
        no_opportunity = mask[..., self.vocabulary.no_opportunity_index]
        if not np.array_equal(no_opportunity, counts == 0):
            raise ValueError("NO_OPPORTUNITY must be exclusive to empty target sets")
        if not bool(mask.any(axis=-1).all()):
            raise ValueError("every row/pair must have at least one acceptable action")

    def as_torch(self, *, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.as_tensor(self.acceptable_action_mask, dtype=torch.bool, device=device)


def encode_acceptable_action_masks(
    targets: SetValuedOpportunityTargets,
    *,
    vocabulary: OpportunityActionVocabulary | None = None,
) -> EncodedAcceptableActions:
    """Encode retained target points as equally acceptable categorical actions.

    The anchor flag is deliberately not read. A non-empty set activates every
    retained point and not ``NO_OPPORTUNITY``. An empty set activates only
    ``NO_OPPORTUNITY``. Encoding remains independent for every pair.
    """

    targets.__post_init__()
    active_vocabulary = vocabulary or OpportunityActionVocabulary.from_schema(
        targets.surface_schema
    )
    active_vocabulary.__post_init__()
    if active_vocabulary.surface_schema != targets.surface_schema:
        raise ValueError("action vocabulary does not match the target surface schema")

    rows = len(targets.decision_indices)
    acceptable = np.zeros(
        (rows, PAIR_COUNT, active_vocabulary.action_count), dtype=bool
    )
    point_to_index = {
        point: index + 1 for index, point in enumerate(active_vocabulary.action_points)
    }
    for row in range(rows):
        for pair in range(PAIR_COUNT):
            count = int(targets.valid_counts[row, pair])
            if count == 0:
                acceptable[row, pair, active_vocabulary.no_opportunity_index] = True
                continue
            encoded_indices: set[int] = set()
            for point_axis in range(count):
                identity = (
                    int(targets.entry_delay_minutes[row, pair, point_axis]),
                    int(targets.exit_offset_minutes[row, pair, point_axis]),
                )
                action_index = point_to_index.get(identity)
                if action_index is None:
                    raise ValueError(f"target point {identity} is absent from the vocabulary")
                if action_index in encoded_indices:
                    raise ValueError("target set contains duplicate categorical actions")
                encoded_indices.add(action_index)
                acceptable[row, pair, action_index] = True

    return EncodedAcceptableActions(
        vocabulary=active_vocabulary,
        decision_indices=np.array(targets.decision_indices, dtype=np.int64, copy=True),
        decision_timestamps_ns=np.array(
            targets.decision_timestamps_ns, dtype=np.int64, copy=True
        ),
        retained_point_counts=np.array(targets.valid_counts, dtype=np.int16, copy=True),
        acceptable_action_mask=acceptable,
    )


def set_valued_categorical_nll(
    logits: torch.Tensor,
    acceptable_action_mask: torch.Tensor,
    *,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> torch.Tensor:
    """Negative log probability assigned to each acceptable action set.

    For each row/pair this is ``logsumexp(all) - logsumexp(acceptable)``.
    Consequently no retained point, including the anchor, receives special
    weight. Empty target sets must be encoded as the singleton
    ``NO_OPPORTUNITY`` action before calling this function.
    """

    if logits.ndim < 3:
        raise ValueError("logits must have shape [..., 10 pairs, actions]")
    if logits.shape[-2] != PAIR_COUNT or logits.shape[-1] < 2:
        raise ValueError("logits must have shape [..., 10 pairs, at least 2 actions]")
    if not torch.is_floating_point(logits):
        raise TypeError("logits must use a floating-point dtype")
    if acceptable_action_mask.dtype != torch.bool:
        raise TypeError("acceptable_action_mask must use bool dtype")
    if acceptable_action_mask.shape != logits.shape:
        raise ValueError("acceptable_action_mask shape must exactly match logits")
    if acceptable_action_mask.device != logits.device:
        raise ValueError("acceptable_action_mask and logits must use the same device")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("logits must contain only finite values")
    if not bool(acceptable_action_mask.any(dim=-1).all()):
        raise ValueError("every row/pair must contain at least one acceptable action")
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")

    all_log_mass = torch.logsumexp(logits, dim=-1)
    acceptable_logits = logits.masked_fill(~acceptable_action_mask, -torch.inf)
    acceptable_log_mass = torch.logsumexp(acceptable_logits, dim=-1)
    loss = all_log_mass - acceptable_log_mass
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


__all__ = [
    "ACCEPTABLE_ACTION_SCHEMA_VERSION",
    "ACTION_VOCABULARY_SCHEMA_VERSION",
    "NO_OPPORTUNITY_ACTION",
    "EncodedAcceptableActions",
    "OpportunityActionVocabulary",
    "encode_acceptable_action_masks",
    "set_valued_categorical_nll",
]

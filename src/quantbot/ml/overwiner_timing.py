from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final

import torch
from torch import nn
from torch.nn import functional as F

from quantbot.ml.overwiner_model import PAIR_COUNT

CONDITIONAL_ACTION_COUNT: Final = 140
ACCEPTABLE_ACTION_SENTINEL: Final = 255

TimingHurdleOutputs = dict[str, torch.Tensor]


@dataclass(frozen=True)
class TimingMetrics:
    """Proper per-pair timing metrics over valid target rows only."""

    valid_count: int
    nonempty_count: int
    joint_set_nll: float
    opportunity_brier: float
    opportunity_log_loss: float
    opportunity_ece: float
    conditional_set_nll: float
    acceptable_set_probability: float
    top1_intersection_rate: float
    top3_intersection_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OverWinerTimingHead(nn.Module):
    """Linear factorized hurdle head attached to a frozen pair representation."""

    def __init__(
        self,
        representation_size: int,
        *,
        action_count: int = CONDITIONAL_ACTION_COUNT,
    ) -> None:
        super().__init__()
        if representation_size < 1:
            raise ValueError("representation_size must be positive")
        if action_count < 1 or action_count >= ACCEPTABLE_ACTION_SENTINEL:
            raise ValueError("action_count must be in [1, 254]")
        self.representation_size = representation_size
        self.action_count = action_count
        self.opportunity_head = nn.Linear(representation_size, 1)
        self.conditional_action_head = nn.Linear(representation_size, action_count)

    def forward(self, representation: torch.Tensor) -> TimingHurdleOutputs:
        _validate_reference_tensor(
            representation,
            final_size=self.representation_size,
            name="representation",
        )
        return {
            "opportunity_logits": self.opportunity_head(representation).squeeze(-1),
            "conditional_action_logits": self.conditional_action_head(representation),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "model_family": "overwiner_factorized_linear_timing_hurdle",
            "representation_size": self.representation_size,
            "conditional_action_count": self.action_count,
            "no_opportunity": "implicit_hurdle_complement",
        }


class PairConstantTimingBaseline(nn.Module):
    """Trainable pair-specific constant hurdle baseline under the same loss."""

    def __init__(self, *, action_count: int = CONDITIONAL_ACTION_COUNT) -> None:
        super().__init__()
        if action_count < 1 or action_count >= ACCEPTABLE_ACTION_SENTINEL:
            raise ValueError("action_count must be in [1, 254]")
        self.action_count = action_count
        self.opportunity_logits = nn.Parameter(torch.zeros(PAIR_COUNT))
        self.conditional_action_logits = nn.Parameter(
            torch.zeros(PAIR_COUNT, action_count)
        )

    def forward(self, reference: torch.Tensor) -> TimingHurdleOutputs:
        """Broadcast constants to the batch/time shape of targets or representations."""

        if reference.ndim not in (3, 4):
            raise ValueError("reference must have shape [batch, time, 10] or [batch, time, 10, d]")
        if reference.shape[2] != PAIR_COUNT:
            raise ValueError("reference must contain exactly ten pairs")
        batch, time = reference.shape[:2]
        return {
            "opportunity_logits": self.opportunity_logits.view(1, 1, PAIR_COUNT).expand(
                batch, time, -1
            ),
            "conditional_action_logits": self.conditional_action_logits.view(
                1, 1, PAIR_COUNT, self.action_count
            ).expand(batch, time, -1, -1),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "model_family": "overwiner_pair_specific_constant_timing_hurdle",
            "conditional_action_count": self.action_count,
            "no_opportunity": "implicit_hurdle_complement",
        }


def _validate_reference_tensor(
    value: torch.Tensor,
    *,
    final_size: int,
    name: str,
) -> None:
    if value.ndim != 4:
        raise ValueError(f"{name} must have shape [batch, time, 10, {final_size}]")
    if value.shape[2] != PAIR_COUNT or value.shape[3] != final_size:
        raise ValueError(f"{name} must have shape [batch, time, 10, {final_size}]")
    if not torch.is_floating_point(value):
        raise TypeError(f"{name} must use a floating-point dtype")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _validate_outputs(outputs: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    if set(outputs) != {"opportunity_logits", "conditional_action_logits"}:
        raise ValueError(
            "timing outputs must contain exactly opportunity_logits and "
            "conditional_action_logits"
        )
    opportunity_logits = outputs["opportunity_logits"]
    action_logits = outputs["conditional_action_logits"]
    if opportunity_logits.ndim != 3 or opportunity_logits.shape[-1] != PAIR_COUNT:
        raise ValueError("opportunity_logits must have shape [batch, time, 10]")
    if action_logits.ndim != 4 or action_logits.shape[:-1] != opportunity_logits.shape:
        raise ValueError(
            "conditional_action_logits must have shape [batch, time, 10, actions]"
        )
    if action_logits.shape[-1] < 1 or action_logits.shape[-1] >= ACCEPTABLE_ACTION_SENTINEL:
        raise ValueError("conditional action count must be in [1, 254]")
    if not torch.is_floating_point(opportunity_logits) or not torch.is_floating_point(
        action_logits
    ):
        raise TypeError("timing logits must use floating-point dtypes")
    if opportunity_logits.dtype != action_logits.dtype:
        raise TypeError("timing logits must use the same dtype")
    if opportunity_logits.device != action_logits.device:
        raise ValueError("timing logits must use the same device")
    if not bool(torch.isfinite(opportunity_logits).all()) or not bool(
        torch.isfinite(action_logits).all()
    ):
        raise ValueError("timing logits must contain only finite values")
    return opportunity_logits, action_logits


def _validate_targets(
    opportunity_logits: torch.Tensor,
    action_logits: torch.Tensor,
    acceptable_action_indices: torch.Tensor,
    target_valid: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if acceptable_action_indices.ndim != 4:
        raise ValueError(
            "acceptable_action_indices must have shape [batch, time, 10, max_actions]"
        )
    if acceptable_action_indices.shape[:-1] != opportunity_logits.shape:
        raise ValueError("acceptable action IDs do not match timing output rows")
    if acceptable_action_indices.shape[-1] < 1:
        raise ValueError("acceptable_action_indices must provide at least one slot")
    if acceptable_action_indices.dtype not in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }:
        raise TypeError("acceptable_action_indices must use an integer dtype")
    if acceptable_action_indices.device != opportunity_logits.device:
        raise ValueError("targets and timing logits must use the same device")

    indices = acceptable_action_indices.to(torch.int64)
    action_count = action_logits.shape[-1]
    present = indices != ACCEPTABLE_ACTION_SENTINEL
    # Persisted vocabulary IDs reserve zero for the implicit NO_OPPORTUNITY
    # outcome. The conditional head therefore maps stored IDs 1..A onto logit
    # positions 0..A-1 only after validating the compact target contract.
    legal = (~present) | ((indices >= 1) & (indices <= action_count))
    if not bool(legal.all()):
        raise ValueError(
            "acceptable action IDs must be in [1, action_count] or use sentinel 255"
        )
    sentinel_seen = (~present).cumsum(dim=-1) > 0
    if bool((present & sentinel_seen).any()):
        raise ValueError("sentinel 255 may only appear after all acceptable action IDs")
    if indices.shape[-1] > 1:
        adjacent_present = present[..., 1:] & present[..., :-1]
        if bool((adjacent_present & (indices[..., 1:] <= indices[..., :-1])).any()):
            raise ValueError("acceptable action IDs must be strictly increasing and unique")

    if target_valid is not None:
        if target_valid.dtype != torch.bool:
            raise TypeError("target_valid must use bool dtype")
        if target_valid.shape != opportunity_logits.shape:
            raise ValueError("target_valid must have shape [batch, time, 10]")
        if target_valid.device != opportunity_logits.device:
            raise ValueError("target_valid and timing logits must use the same device")
        if not bool(target_valid.any()):
            raise ValueError("loss/metrics batch contains no valid target rows")
        if bool((present & ~target_valid[..., None]).any()):
            raise ValueError("invalid target rows must contain sentinel 255 in every action slot")
    return indices, present, target_valid


def _action_membership_mask(
    action_logits: torch.Tensor,
    indices: torch.Tensor,
    present: torch.Tensor,
) -> torch.Tensor:
    # ``scatter_`` is incorrect here: sentinel 255 clamps to the final logit
    # position and a trailing False can overwrite a genuine stored action ID A.
    # Add zero for sentinel slots instead, then convert the accumulated presence
    # values to a boolean membership mask.
    membership_counts = torch.zeros_like(action_logits)
    safe_indices = (indices - 1).clamp(0, action_logits.shape[-1] - 1)
    membership_counts.scatter_add_(-1, safe_indices, present.to(action_logits.dtype))
    return membership_counts > 0


def timing_hurdle_probabilities(
    outputs: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert factorized logits to one coherent NO_OPPORTUNITY-plus-action law."""

    opportunity_logits, action_logits = _validate_outputs(outputs)
    p_opportunity = torch.sigmoid(opportunity_logits)
    conditional = torch.softmax(action_logits, dim=-1)
    return {
        "p_no_opportunity": 1.0 - p_opportunity,
        "p_opportunity": p_opportunity,
        "conditional_action_probability": conditional,
        "p_actions": p_opportunity[..., None] * conditional,
    }


def acceptable_set_probability(
    outputs: Mapping[str, torch.Tensor],
    acceptable_action_indices: torch.Tensor,
) -> torch.Tensor:
    """Return model mass on each target set, treating an empty set as NO_OPPORTUNITY."""

    opportunity_logits, action_logits = _validate_outputs(outputs)
    indices, present, _ = _validate_targets(
        opportunity_logits,
        action_logits,
        acceptable_action_indices,
        None,
    )
    membership = _action_membership_mask(action_logits, indices, present)
    probabilities = timing_hurdle_probabilities(outputs)
    conditional_mass = (
        probabilities["conditional_action_probability"] * membership
    ).sum(dim=-1)
    nonempty = present.any(dim=-1)
    return torch.where(
        nonempty,
        probabilities["p_opportunity"] * conditional_mass,
        probabilities["p_no_opportunity"],
    )


def _factorized_loss_rows(
    opportunity_logits: torch.Tensor,
    action_logits: torch.Tensor,
    indices: torch.Tensor,
    present: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nonempty = present.any(dim=-1)
    occurrence = F.binary_cross_entropy_with_logits(
        opportunity_logits,
        nonempty.to(opportunity_logits.dtype),
        reduction="none",
    )
    conditional = torch.zeros_like(opportunity_logits)
    if bool(nonempty.any()):
        membership = _action_membership_mask(action_logits, indices, present)
        selected_logits = action_logits[nonempty]
        selected_membership = membership[nonempty]
        conditional_values = torch.logsumexp(selected_logits, dim=-1) - torch.logsumexp(
            selected_logits.masked_fill(~selected_membership, -torch.inf), dim=-1
        )
        conditional = conditional.masked_scatter(nonempty, conditional_values)
    return occurrence + conditional, occurrence, conditional


def factorized_timing_set_loss(
    outputs: Mapping[str, torch.Tensor],
    acceptable_action_indices: torch.Tensor,
    target_valid: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Proper unweighted hurdle loss for empty and unordered non-empty target sets."""

    opportunity_logits, action_logits = _validate_outputs(outputs)
    indices, present, validated_target = _validate_targets(
        opportunity_logits,
        action_logits,
        acceptable_action_indices,
        target_valid,
    )
    if validated_target is None:
        raise RuntimeError("target validation unexpectedly omitted target_valid")
    joint, occurrence, conditional = _factorized_loss_rows(
        opportunity_logits,
        action_logits,
        indices,
        present,
    )
    nonempty = present.any(dim=-1)
    valid_nonempty = validated_target & nonempty
    total = joint[validated_target].mean()
    occurrence_loss = occurrence[validated_target].mean()
    conditional_contribution = conditional[validated_target].mean()
    if bool(valid_nonempty.any()):
        conditional_loss = conditional[valid_nonempty].mean()
    else:
        conditional_loss = conditional.sum() * 0.0
    return total, {
        "total": float(total.detach()),
        "occurrence_bce": float(occurrence_loss.detach()),
        "conditional_set_nll": float(conditional_loss.detach()),
        "conditional_contribution": float(conditional_contribution.detach()),
        "valid_rows": float(validated_target.sum().detach()),
        "nonempty_rows": float(valid_nonempty.sum().detach()),
    }


def _binary_ece(
    probability: torch.Tensor,
    target: torch.Tensor,
    *,
    bins: int,
) -> float:
    if bins < 2:
        raise ValueError("calibration_bins must be at least two")
    total = len(probability)
    result = probability.new_zeros(())
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        if index + 1 == bins:
            member = (probability >= lower) & (probability <= upper)
        else:
            member = (probability >= lower) & (probability < upper)
        if bool(member.any()):
            fraction = member.sum().to(probability.dtype) / total
            result = result + fraction * torch.abs(
                probability[member].mean() - target[member].mean()
            )
    return float(result)


@torch.no_grad()
def compute_timing_metrics(
    outputs: Mapping[str, torch.Tensor],
    acceptable_action_indices: torch.Tensor,
    target_valid: torch.Tensor,
    *,
    calibration_bins: int = 10,
) -> TimingMetrics:
    """Compute proper hurdle and set-intersection metrics without choosing a pair."""

    opportunity_logits, action_logits = _validate_outputs(outputs)
    indices, present, validated_target = _validate_targets(
        opportunity_logits,
        action_logits,
        acceptable_action_indices,
        target_valid,
    )
    if validated_target is None:
        raise RuntimeError("target validation unexpectedly omitted target_valid")
    joint, occurrence, conditional = _factorized_loss_rows(
        opportunity_logits,
        action_logits,
        indices,
        present,
    )
    membership = _action_membership_mask(action_logits, indices, present)
    nonempty = present.any(dim=-1)
    valid_nonempty = validated_target & nonempty
    probabilities = timing_hurdle_probabilities(outputs)
    p_opportunity = probabilities["p_opportunity"]
    occurrence_target = nonempty.to(p_opportunity.dtype)
    set_probability = acceptable_set_probability(outputs, acceptable_action_indices)

    if bool(valid_nonempty.any()):
        conditional_set_nll = float(conditional[valid_nonempty].mean())
        ranked = torch.topk(
            action_logits,
            k=min(3, action_logits.shape[-1]),
            dim=-1,
        ).indices
        top_membership = membership.gather(-1, ranked)
        top1 = float(top_membership[..., 0][valid_nonempty].to(torch.float32).mean())
        top3 = float(top_membership.any(dim=-1)[valid_nonempty].to(torch.float32).mean())
    else:
        conditional_set_nll = 0.0
        top1 = 0.0
        top3 = 0.0

    valid_probability = p_opportunity[validated_target]
    valid_target = occurrence_target[validated_target]
    return TimingMetrics(
        valid_count=int(validated_target.sum()),
        nonempty_count=int(valid_nonempty.sum()),
        joint_set_nll=float(joint[validated_target].mean()),
        opportunity_brier=float(((valid_probability - valid_target) ** 2).mean()),
        opportunity_log_loss=float(occurrence[validated_target].mean()),
        opportunity_ece=_binary_ece(
            valid_probability,
            valid_target,
            bins=calibration_bins,
        ),
        conditional_set_nll=conditional_set_nll,
        acceptable_set_probability=float(set_probability[validated_target].mean()),
        top1_intersection_rate=top1,
        top3_intersection_rate=top3,
    )


__all__ = [
    "ACCEPTABLE_ACTION_SENTINEL",
    "CONDITIONAL_ACTION_COUNT",
    "OverWinerTimingHead",
    "PairConstantTimingBaseline",
    "TimingHurdleOutputs",
    "TimingMetrics",
    "acceptable_set_probability",
    "compute_timing_metrics",
    "factorized_timing_set_loss",
    "timing_hurdle_probabilities",
]

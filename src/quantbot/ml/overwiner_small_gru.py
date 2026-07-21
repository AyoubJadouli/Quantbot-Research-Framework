from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Final, cast

import numpy as np
import torch
from torch import nn

from quantbot.ml.overwiner_action_utility import ActionCoordinateTable
from quantbot.ml.overwiner_architecture_screen import (
    ACTION_COUNT,
    CANONICAL_ACTION_COORDINATES,
    LOOKBACK_MINUTES,
)
from quantbot.ml.overwiner_model import FEATURE_COUNT, PAIR_COUNT

HIDDEN_SIZE: Final[int] = 32
PAIR_EMBEDDING_SIZE: Final[int] = 4
CONTEXT_SIZE: Final[int] = 32
FACTOR_RANK: Final[int] = 16
TARGET_SCALE_BPS: Final[float] = 100.0
BASE_ROUND_TRIP_COST_BPS: Final[float] = 21.0
MAXIMUM_TRAINABLE_PARAMETERS: Final[int] = 25_000


@dataclass(frozen=True)
class SmallGRUConfig:
    seed: int = 20260760
    context_dropout: float = 0.10
    target_scale_bps: float = TARGET_SCALE_BPS

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not 0.0 <= self.context_dropout < 1.0:
            raise ValueError("context_dropout must be in [0, 1)")
        if not np.isfinite(self.target_scale_bps) or self.target_scale_bps <= 0.0:
            raise ValueError("target_scale_bps must be finite and positive")


def _canonical_coordinates(
    coordinates: ActionCoordinateTable | None,
) -> ActionCoordinateTable:
    active = coordinates or CANONICAL_ACTION_COORDINATES
    canonical = CANONICAL_ACTION_COORDINATES
    if (
        active.action_count != ACTION_COUNT
        or active.maximum_lookahead_minutes != canonical.maximum_lookahead_minutes
        or not np.array_equal(active.action_ids, canonical.action_ids)
        or not np.array_equal(
            active.entry_delay_minutes,
            canonical.entry_delay_minutes,
        )
        or not np.array_equal(active.exit_offset_minutes, canonical.exit_offset_minutes)
    ):
        raise ValueError("small GRU requires the canonical 140-action coordinate table")
    return active


def trainable_parameter_count(model: nn.Module) -> int:
    """Return the exact trainable scalar count for budget enforcement."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


class SmallGRUExpectedNet(nn.Module):
    """One-layer shared-pair GRU with coordinate-conditioned expected-net scores.

    Inputs contain only the 128 completed one-minute feature rows ending at the
    decision time. The output is one expected-net basis-point score for each of
    ten pairs and 140 canonical timing actions. No target, price, or future row
    enters this module.
    """

    action_coordinates: torch.Tensor

    def __init__(
        self,
        config: SmallGRUConfig | None = None,
        coordinates: ActionCoordinateTable | None = None,
    ) -> None:
        super().__init__()
        active_config = config or SmallGRUConfig()
        active_coordinates = _canonical_coordinates(coordinates)
        self.config = active_config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(active_config.seed)
            self.pair_embedding = nn.Embedding(PAIR_COUNT, PAIR_EMBEDDING_SIZE)
            self.gru = nn.GRU(
                input_size=FEATURE_COUNT + PAIR_EMBEDDING_SIZE,
                hidden_size=HIDDEN_SIZE,
                num_layers=1,
                batch_first=True,
                dropout=0.0,
            )
            self.context_projection = nn.Sequential(
                nn.Linear(3 * HIDDEN_SIZE, CONTEXT_SIZE),
                nn.LayerNorm(CONTEXT_SIZE),
                nn.GELU(),
                nn.Dropout(active_config.context_dropout),
                nn.Linear(CONTEXT_SIZE, FACTOR_RANK),
            )
            self.coordinate_projection = nn.Sequential(
                nn.Linear(4, CONTEXT_SIZE),
                nn.GELU(),
                nn.Linear(CONTEXT_SIZE, FACTOR_RANK),
            )
            self.pair_action_bias_bps = nn.Parameter(
                torch.full((PAIR_COUNT, ACTION_COUNT), -BASE_ROUND_TRIP_COST_BPS)
            )
            self.register_buffer(
                "action_coordinates",
                torch.from_numpy(
                    np.array(
                        active_coordinates.normalized,
                        dtype=np.float32,
                        copy=True,
                    )
                ),
                persistent=True,
            )
            self._initialize_decoder()
        parameters = trainable_parameter_count(self)
        if parameters >= MAXIMUM_TRAINABLE_PARAMETERS:
            raise RuntimeError(
                f"small GRU has {parameters} parameters; budget is strictly below "
                f"{MAXIMUM_TRAINABLE_PARAMETERS}"
            )

    def _initialize_decoder(self) -> None:
        context_output = cast(nn.Linear, self.context_projection[-1])
        coordinate_output = cast(nn.Linear, self.coordinate_projection[-1])
        nn.init.xavier_uniform_(context_output.weight, gain=0.05)
        nn.init.zeros_(context_output.bias)
        nn.init.xavier_uniform_(coordinate_output.weight, gain=0.05)
        nn.init.zeros_(coordinate_output.bias)

    @staticmethod
    def _validate_features(features: torch.Tensor) -> int:
        expected = (LOOKBACK_MINUTES, PAIR_COUNT, FEATURE_COUNT)
        if features.ndim != 4 or tuple(features.shape[1:]) != expected:
            raise ValueError(f"features must have shape [batch, {LOOKBACK_MINUTES}, 10, 44]")
        if int(features.shape[0]) < 1:
            raise ValueError("features must contain at least one batch row")
        if features.dtype != torch.float32:
            raise TypeError("features must use float32 dtype")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("features must contain only finite values")
        return int(features.shape[0])

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch = self._validate_features(features)
        device = features.device
        pair_indices = torch.arange(PAIR_COUNT, dtype=torch.int64, device=device)
        pair = self.pair_embedding(pair_indices)
        pair = pair[None, :, None].expand(batch, PAIR_COUNT, LOOKBACK_MINUTES, -1)
        histories = features.permute(0, 2, 1, 3)
        gru_input = torch.cat((histories, pair), dim=-1).reshape(
            batch * PAIR_COUNT,
            LOOKBACK_MINUTES,
            FEATURE_COUNT + PAIR_EMBEDDING_SIZE,
        )
        encoded, _ = self.gru(gru_input)
        pair_context = encoded[:, -1].reshape(batch, PAIR_COUNT, HIDDEN_SIZE)
        market_context = pair_context.mean(dim=1, keepdim=True).expand(
            batch,
            PAIR_COUNT,
            HIDDEN_SIZE,
        )
        context = self.context_projection(
            torch.cat(
                (pair_context, market_context, pair_context - market_context),
                dim=-1,
            )
        )
        coordinates = self.action_coordinates.to(device=device, dtype=features.dtype)
        actions = self.coordinate_projection(coordinates)
        interaction = torch.einsum("bpr,ar->bpa", context, actions) / math.sqrt(
            FACTOR_RANK
        )
        return (
            interaction * self.config.target_scale_bps
            + self.pair_action_bias_bps.to(device=device, dtype=features.dtype)
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_family": "overwiner_small_gru_coordinate_expected_net",
            "config": asdict(self.config),
            "lookback_minutes": LOOKBACK_MINUTES,
            "pair_count": PAIR_COUNT,
            "feature_count": FEATURE_COUNT,
            "action_count": ACTION_COUNT,
            "gru_layers": 1,
            "hidden_size": HIDDEN_SIZE,
            "gru_input_size": FEATURE_COUNT + PAIR_EMBEDDING_SIZE,
            "pair_embedding_size": PAIR_EMBEDDING_SIZE,
            "encoder_topology": "shared_per_pair_gru_then_synchronized_market_mean",
            "output_units": "bps",
            "initial_bias_bps": -BASE_ROUND_TRIP_COST_BPS,
            "trainable_parameters": trainable_parameter_count(self),
        }


__all__ = [
    "ACTION_COUNT",
    "BASE_ROUND_TRIP_COST_BPS",
    "FACTOR_RANK",
    "HIDDEN_SIZE",
    "LOOKBACK_MINUTES",
    "MAXIMUM_TRAINABLE_PARAMETERS",
    "SmallGRUConfig",
    "SmallGRUExpectedNet",
    "trainable_parameter_count",
]

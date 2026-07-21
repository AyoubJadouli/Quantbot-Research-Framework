from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from quantbot.ml.overwiner import PAIR_COUNT
from quantbot.ml.overwiner_action_utility import ActionCoordinateTable
from quantbot.ml.overwiner_model import FEATURE_COUNT

LOOKBACK_MINUTES: Final[int] = 128
PATCH_MINUTES: Final[int] = 8
PATCH_COUNT: Final[int] = LOOKBACK_MINUTES // PATCH_MINUTES
VALIDATION_LATTICE_MINUTES: Final[int] = 69
MAXIMUM_MODEL_PARAMETERS: Final[int] = 200_000
TARGET_SCALE_BPS: Final[float] = 100.0
TARGET_CLIP_BPS: Final[float] = 500.0
ADDITIONAL_FRICTION_BPS: Final[float] = 10.0

ENTRY_DELAYS_MINUTES: Final[tuple[int, ...]] = (0, 1, 2, 3, 5)
HOLDING_TIME_BANDS_MINUTES: Final[tuple[tuple[int, ...], ...]] = (
    tuple(range(2, 9)),
    tuple(range(12, 19)),
    tuple(range(27, 34)),
    tuple(range(57, 64)),
)
HOLDING_TIMES_MINUTES: Final[tuple[int, ...]] = tuple(
    holding for band in HOLDING_TIME_BANDS_MINUTES for holding in band
)
ACTION_POINTS: Final[tuple[tuple[int, int], ...]] = tuple(
    (delay, delay + holding)
    for delay in ENTRY_DELAYS_MINUTES
    for holding in HOLDING_TIMES_MINUTES
)
ACTION_COUNT: Final[int] = len(ACTION_POINTS)
MAXIMUM_LOOKAHEAD_MINUTES: Final[int] = max(exit_offset for _, exit_offset in ACTION_POINTS)
CANONICAL_ACTION_COORDINATES: Final[ActionCoordinateTable] = (
    ActionCoordinateTable.from_action_points(
        ACTION_POINTS,
        maximum_lookahead_minutes=MAXIMUM_LOOKAHEAD_MINUTES,
    )
)

ArchitectureName = Literal[
    "patch_mixer",
    "dilated_tcn_graph",
    "axial_attention",
]
ARCHITECTURES: Final[tuple[ArchitectureName, ...]] = (
    "patch_mixer",
    "dilated_tcn_graph",
    "axial_attention",
)


@dataclass(frozen=True)
class ArchitectureScreenConfig:
    seed: int = 20260760
    dropout: float = 0.10
    target_scale_bps: float = TARGET_SCALE_BPS
    target_clip_bps: float = TARGET_CLIP_BPS
    absolute_weight: float = 0.25
    pair_centered_weight: float = 0.375
    action_centered_weight: float = 0.375

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not np.isfinite(self.target_scale_bps) or self.target_scale_bps <= 0.0:
            raise ValueError("target_scale_bps must be finite and positive")
        if not np.isfinite(self.target_clip_bps) or self.target_clip_bps <= 0.0:
            raise ValueError("target_clip_bps must be finite and positive")
        if (
            self.absolute_weight != 0.25
            or self.pair_centered_weight != 0.375
            or self.action_centered_weight != 0.375
        ):
            raise ValueError("surface-loss weights are frozen at 0.25/0.375/0.375")


def _validated_coordinates(
    coordinates: ActionCoordinateTable | None,
) -> ActionCoordinateTable:
    active = coordinates or CANONICAL_ACTION_COORDINATES
    canonical = CANONICAL_ACTION_COORDINATES
    if (
        active.action_count != ACTION_COUNT
        or active.maximum_lookahead_minutes != MAXIMUM_LOOKAHEAD_MINUTES
        or not np.array_equal(active.action_ids, canonical.action_ids)
        or not np.array_equal(
            active.entry_delay_minutes,
            canonical.entry_delay_minutes,
        )
        or not np.array_equal(active.exit_offset_minutes, canonical.exit_offset_minutes)
    ):
        raise ValueError("architecture screen requires the canonical 140-action coordinate table")
    return active


def trainable_parameter_count(model: nn.Module) -> int:
    """Return the exact number of trainable scalar parameters."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _enforce_parameter_budget(model: nn.Module) -> None:
    count = trainable_parameter_count(model)
    if count > MAXIMUM_MODEL_PARAMETERS:
        raise RuntimeError(
            f"architecture has {count} trainable parameters; budget is "
            f"{MAXIMUM_MODEL_PARAMETERS}"
        )


def _validate_features(features: torch.Tensor) -> tuple[int, torch.dtype, torch.device]:
    expected = (LOOKBACK_MINUTES, PAIR_COUNT, FEATURE_COUNT)
    if features.ndim != 4 or tuple(features.shape[1:]) != expected:
        raise ValueError(f"features must have shape [batch, {LOOKBACK_MINUTES}, 10, 44]")
    if features.dtype != torch.float32:
        raise TypeError("features must use float32 dtype")
    if not bool(torch.isfinite(features).all()):
        raise ValueError("features must contain only finite values")
    return int(features.shape[0]), features.dtype, features.device


def _pair_indices(device: torch.device) -> torch.Tensor:
    return torch.arange(PAIR_COUNT, dtype=torch.int64, device=device)


def _patch_features(features: torch.Tensor) -> torch.Tensor:
    batch = int(features.shape[0])
    per_pair = features.permute(0, 2, 1, 3).contiguous()
    return per_pair.reshape(
        batch,
        PAIR_COUNT,
        PATCH_COUNT,
        PATCH_MINUTES * FEATURE_COUNT,
    )


def _coordinate_category_indices(
    coordinates: ActionCoordinateTable,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delay_lookup = {value: index for index, value in enumerate(ENTRY_DELAYS_MINUTES)}
    holding_lookup = {
        holding: (band_index, position)
        for band_index, band in enumerate(HOLDING_TIME_BANDS_MINUTES)
        for position, holding in enumerate(band)
    }
    delays = coordinates.entry_delay_minutes.astype(np.int64, copy=False)
    holdings = coordinates.holding_minutes.astype(np.int64, copy=False)
    delay_indices = np.asarray([delay_lookup[int(value)] for value in delays], dtype=np.int64)
    band_indices = np.asarray(
        [holding_lookup[int(value)][0] for value in holdings], dtype=np.int64
    )
    band_positions = np.asarray(
        [holding_lookup[int(value)][1] for value in holdings], dtype=np.int64
    )
    return delay_indices, band_indices, band_positions


class _ActionEmbedding(nn.Module):
    def __init__(
        self,
        coordinates: ActionCoordinateTable,
        output_size: int,
    ) -> None:
        super().__init__()
        delay_indices, band_indices, band_positions = _coordinate_category_indices(coordinates)
        self.register_buffer(
            "action_coordinates",
            torch.from_numpy(np.array(coordinates.normalized, dtype=np.float32, copy=True)),
            persistent=True,
        )
        self.register_buffer(
            "delay_indices",
            torch.from_numpy(delay_indices),
            persistent=True,
        )
        self.register_buffer(
            "band_indices",
            torch.from_numpy(band_indices),
            persistent=True,
        )
        self.register_buffer(
            "band_positions",
            torch.from_numpy(band_positions),
            persistent=True,
        )
        self.delay_embedding = nn.Embedding(len(ENTRY_DELAYS_MINUTES), 8)
        self.band_embedding = nn.Embedding(len(HOLDING_TIME_BANDS_MINUTES), 8)
        self.band_position_embedding = nn.Embedding(
            max(len(band) for band in HOLDING_TIME_BANDS_MINUTES),
            8,
        )
        self.coordinate_projection = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
        )
        self.output_projection = nn.Sequential(
            nn.Linear(40, output_size),
            nn.GELU(),
            nn.Linear(output_size, output_size),
        )

    def forward(self, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        coordinates = self.action_coordinates.to(device=device, dtype=dtype)
        categories = torch.cat(
            (
                self.delay_embedding(self.delay_indices.to(device)),
                self.band_embedding(self.band_indices.to(device)),
                self.band_position_embedding(self.band_positions.to(device)),
                self.coordinate_projection(coordinates),
            ),
            dim=-1,
        )
        return cast(torch.Tensor, self.output_projection(categories.to(dtype=dtype)))


class _MixerBlock(nn.Module):
    def __init__(self, *, dropout: float) -> None:
        super().__init__()
        self.token_norm = nn.LayerNorm(64)
        self.token_mlp = nn.Sequential(
            nn.Linear(PATCH_COUNT, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, PATCH_COUNT),
            nn.Dropout(dropout),
        )
        self.channel_norm = nn.LayerNorm(64)
        self.channel_mlp = nn.Sequential(
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mixed_tokens = self.token_norm(tokens).transpose(-1, -2)
        tokens = tokens + self.token_mlp(mixed_tokens).transpose(-1, -2)
        return cast(torch.Tensor, tokens + self.channel_mlp(self.channel_norm(tokens)))


class PatchMixerExpectedNet(nn.Module):
    """Patch MLP-Mixer returning expected net utility in basis points."""

    def __init__(
        self,
        config: ArchitectureScreenConfig | None = None,
        coordinates: ActionCoordinateTable | None = None,
    ) -> None:
        super().__init__()
        active_config = config or ArchitectureScreenConfig()
        active = _validated_coordinates(coordinates)
        self.config = active_config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(active_config.seed)
            self.patch_projection = nn.Linear(PATCH_MINUTES * FEATURE_COUNT, 64)
            self.pair_embedding = nn.Embedding(PAIR_COUNT, 8)
            self.pair_projection = nn.Linear(8, 64)
            self.mixer_blocks = nn.ModuleList(
                [_MixerBlock(dropout=active_config.dropout) for _ in range(2)]
            )
            self.context_projection = nn.Sequential(
                nn.Linear(384, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(active_config.dropout),
            )
            self.action_embedding = _ActionEmbedding(active, 64)
            self.pair_action_bias_bps = nn.Parameter(
                torch.full((PAIR_COUNT, ACTION_COUNT), -21.0)
            )
        _enforce_parameter_budget(self)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, dtype, device = _validate_features(features)
        tokens = self.patch_projection(_patch_features(features))
        pair = self.pair_projection(self.pair_embedding(_pair_indices(device)))
        tokens = tokens + pair.to(dtype=dtype)[None, :, None, :]
        for block in self.mixer_blocks:
            tokens = block(tokens)
        summary = torch.cat((tokens[:, :, -1], tokens.mean(dim=2)), dim=-1)
        market = summary.mean(dim=1, keepdim=True).expand(batch, PAIR_COUNT, -1)
        context = self.context_projection(torch.cat((summary, market, summary - market), dim=-1))
        actions = self.action_embedding(dtype=dtype, device=device)
        scores = torch.einsum("bpc,ac->bpa", context, actions) / math.sqrt(64.0)
        return (
            scores * self.config.target_scale_bps
            + self.pair_action_bias_bps.to(dtype=dtype)
        )


class _DepthwiseCausalBlock(nn.Module):
    def __init__(self, *, dilation: int, dropout: float) -> None:
        super().__init__()
        self.dilation = dilation
        self.depthwise_weight = nn.Parameter(torch.empty(64, 5))
        self.depthwise_bias = nn.Parameter(torch.empty(64))
        nn.init.kaiming_uniform_(self.depthwise_weight, a=math.sqrt(5.0))
        bound = 1.0 / math.sqrt(5.0)
        nn.init.uniform_(self.depthwise_bias, -bound, bound)
        self.pointwise = nn.Conv1d(64, 128, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(64)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        convolved = self.depthwise_bias[None, :, None].expand_as(values)
        for kernel_position in range(5):
            lag = (4 - kernel_position) * self.dilation
            shifted = values if lag == 0 else F.pad(values[:, :, :-lag], (lag, 0))
            weight = self.depthwise_weight[:, kernel_position][None, :, None]
            convolved = convolved + shifted * weight
        convolved = F.glu(self.pointwise(convolved), dim=1)
        residual = values + self.dropout(convolved)
        return cast(torch.Tensor, self.norm(residual.transpose(1, 2)).transpose(1, 2))


def band_aware_action_adjacency(
    coordinates: ActionCoordinateTable | None = None,
    *,
    normalized: bool = False,
) -> torch.Tensor:
    """Build the fixed action graph without bridging the four duration bands."""

    active = _validated_coordinates(coordinates)
    delays = active.entry_delay_minutes.astype(np.int64, copy=False)
    holdings = active.holding_minutes.astype(np.int64, copy=False)
    lookup = {
        (int(delay), int(holding)): position
        for position, (delay, holding) in enumerate(zip(delays, holdings, strict=True))
    }
    adjacency = np.eye(ACTION_COUNT, dtype=np.float32)
    for delay_index, delay in enumerate(ENTRY_DELAYS_MINUTES):
        for band in HOLDING_TIME_BANDS_MINUTES:
            for left_holding, right_holding in zip(band[:-1], band[1:], strict=True):
                left = lookup[(delay, left_holding)]
                right = lookup[(delay, right_holding)]
                adjacency[left, right] = 1.0
                adjacency[right, left] = 1.0
        if delay_index + 1 < len(ENTRY_DELAYS_MINUTES):
            next_delay = ENTRY_DELAYS_MINUTES[delay_index + 1]
            for holding in HOLDING_TIMES_MINUTES:
                left = lookup[(delay, holding)]
                right = lookup[(next_delay, holding)]
                adjacency[left, right] = 1.0
                adjacency[right, left] = 1.0
    if normalized:
        degrees = adjacency.sum(axis=1)
        inverse_sqrt = np.power(degrees, -0.5, dtype=np.float32)
        adjacency = inverse_sqrt[:, None] * adjacency * inverse_sqrt[None, :]
    return torch.from_numpy(adjacency)


class _ActionGraphLayer(nn.Module):
    def __init__(self, *, dropout: float) -> None:
        super().__init__()
        self.message = nn.Linear(32, 32)
        self.norm = nn.LayerNorm(32)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        nodes: torch.Tensor,
        destinations: torch.Tensor,
        sources: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        messages = nodes.index_select(2, sources) * weights[None, None, :, None]
        aggregated = torch.zeros_like(nodes).index_add(2, destinations, messages)
        update = self.dropout(F.gelu(self.message(aggregated)))
        return cast(torch.Tensor, self.norm(nodes + update))


class _ActionGraphDecoder(nn.Module):
    def __init__(
        self,
        coordinates: ActionCoordinateTable,
        *,
        dropout: float,
    ) -> None:
        super().__init__()
        self.action_embedding = _ActionEmbedding(coordinates, 32)
        self.context_film = nn.Linear(64, 64)
        self.layers = nn.ModuleList(
            [_ActionGraphLayer(dropout=dropout) for _ in range(3)]
        )
        self.output = nn.Linear(32, 1)
        self.pair_action_bias_bps = nn.Parameter(
            torch.full((PAIR_COUNT, ACTION_COUNT), -21.0)
        )
        adjacency = band_aware_action_adjacency(coordinates, normalized=True)
        edges = torch.nonzero(adjacency, as_tuple=False)
        self.register_buffer("adjacency", adjacency, persistent=True)
        self.register_buffer("edge_destinations", edges[:, 0], persistent=True)
        self.register_buffer("edge_sources", edges[:, 1], persistent=True)
        self.register_buffer(
            "edge_weights",
            adjacency[edges[:, 0], edges[:, 1]],
            persistent=True,
        )

    def forward(self, context: torch.Tensor, *, target_scale_bps: float) -> torch.Tensor:
        dtype = context.dtype
        device = context.device
        base = self.action_embedding(dtype=dtype, device=device)
        gamma, beta = self.context_film(context).chunk(2, dim=-1)
        nodes = base[None, None] * (1.0 + gamma[:, :, None]) + beta[:, :, None]
        destinations = self.edge_destinations.to(device=device)
        sources = self.edge_sources.to(device=device)
        weights = self.edge_weights.to(device=device, dtype=dtype)
        for layer in self.layers:
            nodes = layer(nodes, destinations, sources, weights)
        scores = self.output(nodes).squeeze(-1) * target_scale_bps
        return cast(torch.Tensor, scores + self.pair_action_bias_bps.to(dtype=dtype))


class DilatedTCNActionGraphExpectedNet(nn.Module):
    """Dilated causal TCN and action graph returning expected net basis points."""

    def __init__(
        self,
        config: ArchitectureScreenConfig | None = None,
        coordinates: ActionCoordinateTable | None = None,
    ) -> None:
        super().__init__()
        active_config = config or ArchitectureScreenConfig()
        active = _validated_coordinates(coordinates)
        self.config = active_config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(active_config.seed)
            self.input_projection = nn.Conv1d(FEATURE_COUNT, 64, kernel_size=1)
            self.pair_embedding = nn.Embedding(PAIR_COUNT, 8)
            self.pair_projection = nn.Linear(8, 64)
            self.temporal_blocks = nn.ModuleList(
                [
                    _DepthwiseCausalBlock(
                        dilation=dilation,
                        dropout=active_config.dropout,
                    )
                    for dilation in (1, 2, 4, 8, 16)
                ]
            )
            self.context_projection = nn.Sequential(
                nn.Linear(192, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(active_config.dropout),
            )
            self.action_graph = _ActionGraphDecoder(
                active,
                dropout=active_config.dropout,
            )
        _enforce_parameter_budget(self)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, dtype, device = _validate_features(features)
        per_pair = features.permute(0, 2, 3, 1).reshape(
            batch * PAIR_COUNT,
            FEATURE_COUNT,
            LOOKBACK_MINUTES,
        )
        temporal = self.input_projection(per_pair)
        pair = self.pair_projection(self.pair_embedding(_pair_indices(device)))
        pair = pair.to(dtype=dtype)[None].expand(batch, -1, -1).reshape(
            batch * PAIR_COUNT,
            64,
            1,
        )
        temporal = temporal + pair
        for block in self.temporal_blocks:
            temporal = block(temporal)
        context = temporal[:, :, -1].reshape(batch, PAIR_COUNT, 64)
        market = context.mean(dim=1, keepdim=True).expand(batch, PAIR_COUNT, -1)
        context = self.context_projection(torch.cat((context, market, context - market), dim=-1))
        return cast(
            torch.Tensor,
            self.action_graph(
                context,
                target_scale_bps=self.config.target_scale_bps,
            ),
        )


class AxialAttentionExpectedNet(nn.Module):
    """Axial temporal/set attention returning expected net utility in basis points."""

    def __init__(
        self,
        config: ArchitectureScreenConfig | None = None,
        coordinates: ActionCoordinateTable | None = None,
    ) -> None:
        super().__init__()
        active_config = config or ArchitectureScreenConfig()
        active = _validated_coordinates(coordinates)
        self.config = active_config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(active_config.seed)
            self.patch_projection = nn.Linear(PATCH_MINUTES * FEATURE_COUNT, 64)
            self.pair_embedding = nn.Embedding(PAIR_COUNT, 8)
            self.pair_projection = nn.Linear(8, 64)
            self.temporal_layers = nn.ModuleList(
                [self._transformer_layer(active_config.dropout) for _ in range(2)]
            )
            self.pair_layers = nn.ModuleList(
                [self._transformer_layer(active_config.dropout) for _ in range(2)]
            )
            self.action_embedding = _ActionEmbedding(active, 64)
            self.action_attention = nn.MultiheadAttention(
                64,
                4,
                dropout=active_config.dropout,
                batch_first=True,
            )
            self.output_norm = nn.LayerNorm(64)
            self.output = nn.Linear(64, 1)
            self.pair_action_bias_bps = nn.Parameter(
                torch.full((PAIR_COUNT, ACTION_COUNT), -21.0)
            )
            self.register_buffer(
                "causal_patch_mask",
                torch.triu(
                    torch.ones(PATCH_COUNT, PATCH_COUNT, dtype=torch.bool),
                    diagonal=1,
                ),
                persistent=True,
            )
        _enforce_parameter_budget(self)

    @staticmethod
    def _transformer_layer(dropout: float) -> nn.TransformerEncoderLayer:
        return nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, dtype, device = _validate_features(features)
        tokens = self.patch_projection(_patch_features(features))
        pair = self.pair_projection(self.pair_embedding(_pair_indices(device)))
        tokens = tokens + pair.to(dtype=dtype)[None, :, None, :]
        temporal = tokens.reshape(batch * PAIR_COUNT, PATCH_COUNT, 64)
        mask = self.causal_patch_mask.to(device=device)
        for layer in self.temporal_layers:
            temporal = layer(temporal, src_mask=mask)
        temporal = temporal.reshape(batch, PAIR_COUNT, PATCH_COUNT, 64)
        pair_context = temporal[:, :, -1]
        for layer in self.pair_layers:
            pair_context = layer(pair_context)
        actions = self.action_embedding(dtype=dtype, device=device)
        queries = actions[None, None] + pair_context[:, :, None]
        flat_queries = queries.reshape(batch * PAIR_COUNT, ACTION_COUNT, 64)
        flat_temporal = temporal.reshape(batch * PAIR_COUNT, PATCH_COUNT, 64)
        decoded, _ = self.action_attention(
            flat_queries,
            flat_temporal,
            flat_temporal,
            need_weights=False,
        )
        decoded = self.output_norm(decoded + flat_queries)
        scores = self.output(decoded).squeeze(-1).reshape(batch, PAIR_COUNT, ACTION_COUNT)
        return cast(
            torch.Tensor,
            scores * self.config.target_scale_bps
            + self.pair_action_bias_bps.to(dtype=dtype),
        )


def complete_surface_loss(
    predicted_net_bps: torch.Tensor,
    target_net_bps: torch.Tensor,
    *,
    config: ArchitectureScreenConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Score finite complete surfaces, with prediction and target both in bps."""

    active = config or ArchitectureScreenConfig()
    expected = (PAIR_COUNT, ACTION_COUNT)
    if (
        predicted_net_bps.ndim != 3
        or tuple(predicted_net_bps.shape[1:]) != expected
        or target_net_bps.shape != predicted_net_bps.shape
    ):
        raise ValueError("prediction and target must have shape [batch, 10, 140]")
    if not torch.is_floating_point(predicted_net_bps) or not torch.is_floating_point(
        target_net_bps
    ):
        raise TypeError("prediction and target must use floating-point dtypes")
    if predicted_net_bps.device != target_net_bps.device:
        raise ValueError("prediction and target must share one device")
    if not bool(torch.isfinite(predicted_net_bps).all()) or not bool(
        torch.isfinite(target_net_bps).all()
    ):
        raise ValueError("complete surfaces must contain only finite values")
    predicted = predicted_net_bps / active.target_scale_bps
    target = target_net_bps.clamp(
        -active.target_clip_bps,
        active.target_clip_bps,
    ) / active.target_scale_bps
    absolute_mse = (predicted - target).square().mean()
    pair_centered_mse = (
        (predicted - predicted.mean(dim=1, keepdim=True))
        - (target - target.mean(dim=1, keepdim=True))
    ).square().mean()
    action_centered_mse = (
        (predicted - predicted.mean(dim=2, keepdim=True))
        - (target - target.mean(dim=2, keepdim=True))
    ).square().mean()
    total = (
        active.absolute_weight * absolute_mse
        + active.pair_centered_weight * pair_centered_mse
        + active.action_centered_weight * action_centered_mse
    )
    return total, {
        "total": float(total.detach()),
        "absolute_mse": float(absolute_mse.detach()),
        "pair_centered_mse": float(pair_centered_mse.detach()),
        "action_centered_mse": float(action_centered_mse.detach()),
        "complete_surfaces": float(predicted.shape[0]),
        "absolute_weight": active.absolute_weight,
        "pair_centered_weight": active.pair_centered_weight,
        "action_centered_weight": active.action_centered_weight,
        "target_scale_bps": active.target_scale_bps,
        "target_clip_bps": active.target_clip_bps,
    }


def surface_metrics_numpy(
    predicted_net_bps: np.ndarray,
    target_net_bps: np.ndarray,
    *,
    config: ArchitectureScreenConfig | None = None,
) -> dict[str, float]:
    """Return the three frozen complete-surface errors in bps squared."""

    active = config or ArchitectureScreenConfig()
    predicted = np.asarray(predicted_net_bps)
    target = np.asarray(target_net_bps)
    if (
        predicted.ndim != 3
        or predicted.shape[1:] != (PAIR_COUNT, ACTION_COUNT)
        or target.shape != predicted.shape
    ):
        raise ValueError("prediction and target must have shape [batch, 10, 140]")
    if predicted.dtype.kind != "f" or target.dtype.kind != "f":
        raise TypeError("prediction and target must use floating-point dtypes")
    if not bool(np.isfinite(predicted).all()) or not bool(np.isfinite(target).all()):
        raise ValueError("complete surfaces must contain only finite values")
    clipped = np.clip(target, -active.target_clip_bps, active.target_clip_bps)
    absolute_mse = float(np.square(predicted - clipped).mean(dtype=np.float64))
    pair_residual = (predicted - predicted.mean(axis=1, keepdims=True)) - (
        clipped - clipped.mean(axis=1, keepdims=True)
    )
    action_residual = (predicted - predicted.mean(axis=2, keepdims=True)) - (
        clipped - clipped.mean(axis=2, keepdims=True)
    )
    pair_centered_mse = float(np.square(pair_residual).mean(dtype=np.float64))
    action_centered_mse = float(np.square(action_residual).mean(dtype=np.float64))
    total = (
        active.absolute_weight * absolute_mse
        + active.pair_centered_weight * pair_centered_mse
        + active.action_centered_weight * action_centered_mse
    )
    return {
        "total_mse_bps2": total,
        "absolute_mse_bps2": absolute_mse,
        "pair_centered_mse_bps2": pair_centered_mse,
        "action_centered_mse_bps2": action_centered_mse,
        "complete_surfaces": float(predicted.shape[0]),
    }


def deterministic_fit_positions(
    start: int,
    stop: int,
    *,
    seed: int,
    sample_count: int = 4_096,
    pass_index: int = 0,
) -> np.ndarray:
    """Return a reproducible, interval-distributed sample for one fit pass."""

    if min(start, stop, seed, sample_count, pass_index) < 0 or sample_count == 0:
        raise ValueError("positions, seed, sample_count, and pass_index must be positive")
    first = max(start, LOOKBACK_MINUTES - 1)
    if stop <= first:
        raise ValueError("training interval contains no complete lookback window")
    eligible_count = stop - first
    if sample_count > eligible_count:
        raise ValueError("sample_count exceeds eligible fit positions")
    positions = np.linspace(first, stop - 1, sample_count, dtype=np.int64)
    if len(np.unique(positions)) != sample_count:
        raise RuntimeError("distributed fit positions must remain unique")
    generator = np.random.default_rng(np.random.SeedSequence((seed, pass_index)))
    generator.shuffle(positions)
    positions.setflags(write=False)
    return positions


def deterministic_training_positions(
    start: int,
    stop: int,
    *,
    seed: int,
    sample_count: int = 4_096,
    pass_index: int = 0,
) -> np.ndarray:
    """Compatibility alias for :func:`deterministic_fit_positions`."""

    return deterministic_fit_positions(
        start,
        stop,
        seed=seed,
        sample_count=sample_count,
        pass_index=pass_index,
    )


def validation_lattice_positions(start: int, stop: int) -> np.ndarray:
    """Return the frozen, non-overlapping 69-minute validation lattice."""

    if start < 0 or stop <= start:
        raise ValueError("validation interval must be non-negative and non-empty")
    positions = np.arange(start, stop, VALIDATION_LATTICE_MINUTES, dtype=np.int64)
    positions.setflags(write=False)
    return positions


def cash_aware_regret(
    predicted_net_bps: np.ndarray,
    realized_net_bps: np.ndarray,
    *,
    additional_friction_bps: float = ADDITIONAL_FRICTION_BPS,
) -> np.ndarray:
    """Return per-row regret for predicted argmax versus stressed cash-or-trade oracle."""

    predicted = np.asarray(predicted_net_bps)
    realized = np.asarray(realized_net_bps)
    if (
        predicted.ndim != 3
        or predicted.shape[1:] != (PAIR_COUNT, ACTION_COUNT)
        or realized.shape != predicted.shape
    ):
        raise ValueError("predicted and realized surfaces must have shape [rows, 10, 140]")
    if predicted.dtype.kind != "f" or realized.dtype.kind != "f":
        raise TypeError("predicted and realized surfaces must use floating-point dtypes")
    if not np.isfinite(predicted).all() or not np.isfinite(realized).all():
        raise ValueError("predicted and realized surfaces must be finite")
    if not np.isfinite(additional_friction_bps) or additional_friction_bps < 0.0:
        raise ValueError("additional friction must be finite and non-negative")
    rows = len(predicted)
    stressed_prediction = predicted.reshape(rows, -1) - additional_friction_bps
    stressed_realized = realized.reshape(rows, -1) - additional_friction_bps
    selected_positions = np.argmax(stressed_prediction, axis=1)
    selected_prediction = stressed_prediction[np.arange(rows), selected_positions]
    traded = selected_prediction > 0.0
    selected_realized = np.where(
        traded,
        stressed_realized[np.arange(rows), selected_positions],
        0.0,
    )
    oracle_realized = np.maximum(stressed_realized.max(axis=1), 0.0)
    regret = np.maximum(oracle_realized - selected_realized, 0.0).astype(
        np.float64,
        copy=False,
    )
    regret.setflags(write=False)
    return cast(np.ndarray, regret)


def cash_aware_regret_bps(
    predicted_net_bps: np.ndarray,
    realized_net_bps: np.ndarray,
    *,
    additional_friction_bps: float = ADDITIONAL_FRICTION_BPS,
) -> np.ndarray:
    """Compatibility alias for :func:`cash_aware_regret`."""

    return cash_aware_regret(
        predicted_net_bps,
        realized_net_bps,
        additional_friction_bps=additional_friction_bps,
    )


def build_architecture(
    name: str,
    config: ArchitectureScreenConfig | None = None,
    coordinates: ActionCoordinateTable | None = None,
) -> nn.Module:
    """Construct one of the three frozen CPU-screen architecture families."""

    if name not in ARCHITECTURES:
        choices = ", ".join(ARCHITECTURES)
        raise ValueError(f"architecture must be one of: {choices}")
    architecture: ArchitectureName = name
    active = config or ArchitectureScreenConfig()
    if architecture == "patch_mixer":
        return PatchMixerExpectedNet(active, coordinates)
    if architecture == "dilated_tcn_graph":
        return DilatedTCNActionGraphExpectedNet(active, coordinates)
    if architecture == "axial_attention":
        return AxialAttentionExpectedNet(active, coordinates)
    raise RuntimeError("unreachable architecture")


__all__ = [
    "ACTION_COUNT",
    "ACTION_POINTS",
    "ADDITIONAL_FRICTION_BPS",
    "ARCHITECTURES",
    "ArchitectureName",
    "ArchitectureScreenConfig",
    "AxialAttentionExpectedNet",
    "CANONICAL_ACTION_COORDINATES",
    "DilatedTCNActionGraphExpectedNet",
    "ENTRY_DELAYS_MINUTES",
    "HOLDING_TIME_BANDS_MINUTES",
    "HOLDING_TIMES_MINUTES",
    "LOOKBACK_MINUTES",
    "MAXIMUM_LOOKAHEAD_MINUTES",
    "MAXIMUM_MODEL_PARAMETERS",
    "PatchMixerExpectedNet",
    "TARGET_CLIP_BPS",
    "TARGET_SCALE_BPS",
    "VALIDATION_LATTICE_MINUTES",
    "band_aware_action_adjacency",
    "build_architecture",
    "cash_aware_regret",
    "cash_aware_regret_bps",
    "complete_surface_loss",
    "deterministic_fit_positions",
    "deterministic_training_positions",
    "surface_metrics_numpy",
    "trainable_parameter_count",
    "validation_lattice_positions",
]

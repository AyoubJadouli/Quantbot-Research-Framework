from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PAIR_COUNT = 10
FEATURE_COUNT = 44
EXIT_HORIZONS_MINUTES = (5, 15, 30, 60)
QUANTILE_LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
TARGET_SCALE_BPS = 100.0

Architecture = Literal[
    "gru",
    "lstm",
    "hybrid_parallel",
    "gru_lstm",
    "lstm_gru",
]
LSTMState = tuple[torch.Tensor, torch.Tensor]
HybridState = tuple[torch.Tensor, LSTMState]
HiddenState = torch.Tensor | LSTMState | HybridState | None

SUPPORTED_ARCHITECTURES: tuple[Architecture, ...] = (
    "gru",
    "lstm",
    "hybrid_parallel",
    "gru_lstm",
    "lstm_gru",
)


@dataclass(frozen=True)
class OverWinerModelConfig:
    architecture: Architecture = "gru"
    feature_count: int = FEATURE_COUNT
    pair_count: int = PAIR_COUNT
    pair_embedding_size: int = 8
    hidden_size: int = 48
    recurrent_layers: int = 1
    head_size: int = 64
    dropout: float = 0.10
    seed: int = 20260702

    def __post_init__(self) -> None:
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                "architecture must be gru, lstm, hybrid_parallel, gru_lstm, or lstm_gru"
            )
        if self.feature_count < 1 or self.pair_count != PAIR_COUNT:
            raise ValueError("model requires ten pairs and at least one feature")
        if (
            min(
                self.pair_embedding_size,
                self.hidden_size,
                self.recurrent_layers,
                self.head_size,
            )
            < 1
        ):
            raise ValueError("model dimensions and layer count must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class OverWinerLossConfig:
    mean_weight: float = 0.35
    quantile_weight: float = 0.45
    positive_weight: float = 0.10
    goal_weight: float = 0.10
    target_clip_bps: float = 500.0

    def __post_init__(self) -> None:
        weights = (
            self.mean_weight,
            self.quantile_weight,
            self.positive_weight,
            self.goal_weight,
        )
        if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
            raise ValueError("loss weights must be non-negative with a positive sum")
        if self.target_clip_bps <= 0.0:
            raise ValueError("target_clip_bps must be positive")


class OverWinerSequenceModel(nn.Module):
    """Shared-pair causal recurrent model over a synchronized ten-pair panel."""

    def __init__(self, config: OverWinerModelConfig) -> None:
        super().__init__()
        torch.manual_seed(config.seed)
        self.config = config
        pair_size = config.pair_embedding_size
        self.market_projection = nn.Linear(config.feature_count, pair_size)
        self.market_norm = nn.LayerNorm(pair_size)
        self.pair_embedding = nn.Embedding(config.pair_count, pair_size)
        self.cross_projection = nn.Sequential(
            nn.Linear(config.pair_count * pair_size, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        recurrent_dropout = config.dropout if config.recurrent_layers > 1 else 0.0
        self.recurrent: nn.GRU | nn.LSTM | None = None
        self.gru_recurrent: nn.GRU | None = None
        self.lstm_recurrent: nn.LSTM | None = None
        self.hybrid_gate: nn.Linear | None = None
        self.hybrid_norm: nn.LayerNorm | None = None
        if config.architecture in ("gru", "lstm"):
            recurrent_type = nn.GRU if config.architecture == "gru" else nn.LSTM
            self.recurrent = recurrent_type(
                config.hidden_size,
                config.hidden_size,
                num_layers=config.recurrent_layers,
                batch_first=True,
                dropout=recurrent_dropout,
            )
        else:
            self.gru_recurrent = nn.GRU(
                config.hidden_size,
                config.hidden_size,
                num_layers=config.recurrent_layers,
                batch_first=True,
                dropout=recurrent_dropout,
            )
            self.lstm_recurrent = nn.LSTM(
                config.hidden_size,
                config.hidden_size,
                num_layers=config.recurrent_layers,
                batch_first=True,
                dropout=recurrent_dropout,
            )
            if config.architecture == "hybrid_parallel":
                self.hybrid_gate = nn.Linear(2 * config.hidden_size, config.hidden_size)
            else:
                self.hybrid_norm = nn.LayerNorm(config.hidden_size)
        self.pair_head = nn.Sequential(
            nn.Linear(config.hidden_size + pair_size, config.head_size),
            nn.LayerNorm(config.head_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        horizon_count = len(EXIT_HORIZONS_MINUTES)
        quantile_count = len(QUANTILE_LEVELS)
        self.mean_head = nn.Linear(config.head_size, horizon_count)
        self.quantile_head = nn.Linear(config.head_size, horizon_count * quantile_count)
        self.positive_head = nn.Linear(config.head_size, horizon_count)
        self.goal_head = nn.Linear(config.head_size, horizon_count)
        self._initialize_quantile_head(horizon_count, quantile_count)

    def _initialize_quantile_head(self, horizons: int, quantiles: int) -> None:
        nn.init.xavier_uniform_(self.quantile_head.weight, gain=0.25)
        bias = self.quantile_head.bias.view(horizons, quantiles)
        with torch.no_grad():
            bias[:, 0].fill_(-0.5)
            bias[:, 1:].fill_(-2.5)

    def initial_state(self, batch_size: int, device: torch.device) -> HiddenState:
        shape = (self.config.recurrent_layers, batch_size, self.config.hidden_size)
        hidden = torch.zeros(shape, dtype=torch.float32, device=device)
        if self.config.architecture == "lstm":
            return hidden, torch.zeros_like(hidden)
        if self.config.architecture not in ("gru", "lstm"):
            return hidden.clone(), (hidden.clone(), torch.zeros_like(hidden))
        return hidden

    @staticmethod
    def detach_state(state: HiddenState) -> HiddenState:
        if state is None:
            return None
        if isinstance(state, tuple):
            return tuple(OverWinerSequenceModel.detach_state(value) for value in state)  # type: ignore[return-value]
        return state.detach()

    @staticmethod
    def _lstm_state(state: HiddenState) -> LSTMState | None:
        if state is None:
            return None
        if (
            not isinstance(state, tuple)
            or len(state) != 2
            or not isinstance(state[0], torch.Tensor)
            or not isinstance(state[1], torch.Tensor)
        ):
            raise ValueError("LSTM state must be a (hidden, cell) tensor tuple")
        return state[0], state[1]

    @staticmethod
    def _hybrid_state(state: HiddenState) -> tuple[torch.Tensor | None, LSTMState | None]:
        if state is None:
            return None, None
        if (
            not isinstance(state, tuple)
            or len(state) != 2
            or not isinstance(state[0], torch.Tensor)
        ):
            raise ValueError("hybrid state must contain GRU and LSTM states")
        lstm_state = OverWinerSequenceModel._lstm_state(state[1])
        return state[0], lstm_state

    def _recurrent_forward(
        self, cross: torch.Tensor, state: HiddenState
    ) -> tuple[torch.Tensor, HiddenState]:
        architecture = self.config.architecture
        if architecture == "gru":
            if self.recurrent is None or not isinstance(self.recurrent, nn.GRU):
                raise RuntimeError("GRU recurrent core is not initialized")
            if state is not None and not isinstance(state, torch.Tensor):
                raise ValueError("GRU state must be a tensor")
            return cast(tuple[torch.Tensor, torch.Tensor], self.recurrent(cross, state))
        if architecture == "lstm":
            if self.recurrent is None or not isinstance(self.recurrent, nn.LSTM):
                raise RuntimeError("LSTM recurrent core is not initialized")
            return cast(
                tuple[torch.Tensor, LSTMState],
                self.recurrent(cross, self._lstm_state(state)),
            )

        if self.gru_recurrent is None or self.lstm_recurrent is None:
            raise RuntimeError("hybrid recurrent cores are not initialized")
        gru_state, lstm_state = self._hybrid_state(state)
        if architecture == "hybrid_parallel":
            gru_output, next_gru = self.gru_recurrent(cross, gru_state)
            lstm_output, next_lstm = self.lstm_recurrent(cross, lstm_state)
            if self.hybrid_gate is None:
                raise RuntimeError("parallel hybrid gate is not initialized")
            gate = torch.sigmoid(self.hybrid_gate(torch.cat((gru_output, lstm_output), dim=-1)))
            temporal = gate * gru_output + (1.0 - gate) * lstm_output
            return temporal, (next_gru, next_lstm)

        if self.hybrid_norm is None:
            raise RuntimeError("sequential hybrid normalization is not initialized")
        if architecture == "gru_lstm":
            gru_output, next_gru = self.gru_recurrent(cross, gru_state)
            lstm_output, next_lstm = self.lstm_recurrent(gru_output, lstm_state)
            temporal = self.hybrid_norm(lstm_output + gru_output)
            return temporal, (next_gru, next_lstm)
        if architecture == "lstm_gru":
            lstm_output, next_lstm = self.lstm_recurrent(cross, lstm_state)
            gru_output, next_gru = self.gru_recurrent(lstm_output, gru_state)
            temporal = self.hybrid_norm(gru_output + lstm_output)
            return temporal, (next_gru, next_lstm)
        raise RuntimeError("unsupported recurrent architecture")

    def pair_representation(
        self,
        features: torch.Tensor,
        state: HiddenState = None,
    ) -> tuple[torch.Tensor, HiddenState]:
        """Return the causal per-pair head representation and recurrent state.

        This is the public attachment point for research-only auxiliary heads. It
        deliberately reuses the exact computation that legacy ``forward`` used,
        so exposing the representation adds no parameters and does not rename any
        checkpoint keys.
        """

        if features.ndim != 4:
            raise ValueError("features must have shape [batch, time, 10, feature_count]")
        batch, time, pairs, feature_count = features.shape
        if pairs != self.config.pair_count or feature_count != self.config.feature_count:
            raise ValueError("feature tensor does not match the model schema")
        pair_ids = torch.arange(pairs, device=features.device)
        tokens = self.market_projection(features)
        tokens = self.market_norm(tokens)
        tokens = F.gelu(tokens + self.pair_embedding(pair_ids)[None, None, :, :])
        cross = self.cross_projection(tokens.reshape(batch, time, -1))
        temporal, next_state = self._recurrent_forward(cross, state)
        expanded = temporal[:, :, None, :].expand(-1, -1, pairs, -1)
        representation = self.pair_head(torch.cat([expanded, tokens], dim=-1))
        return representation, next_state

    def forward(
        self,
        features: torch.Tensor,
        state: HiddenState = None,
    ) -> tuple[dict[str, torch.Tensor], HiddenState]:
        representation, next_state = self.pair_representation(features, state)
        batch, time, pairs, _ = representation.shape
        mean = self.mean_head(representation)
        raw_quantiles = self.quantile_head(representation).reshape(
            batch,
            time,
            pairs,
            len(EXIT_HORIZONS_MINUTES),
            len(QUANTILE_LEVELS),
        )
        base = raw_quantiles[..., :1]
        increments = F.softplus(raw_quantiles[..., 1:])
        quantiles = torch.cat([base, base + torch.cumsum(increments, dim=-1)], dim=-1)
        return (
            {
                "mean_net": mean,
                "net_quantiles": quantiles,
                "positive_logits": self.positive_head(representation),
                "goal30_logits": self.goal_head(representation),
            },
            next_state,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_family": "overwiner_shared_pair_causal_sequence",
            "config": asdict(self.config),
            "exit_horizons_minutes": list(EXIT_HORIZONS_MINUTES),
            "quantile_levels": list(QUANTILE_LEVELS),
            "target_scale_bps": TARGET_SCALE_BPS,
        }


def _pinball_loss(
    predictions: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    levels = torch.tensor(QUANTILE_LEVELS, dtype=predictions.dtype, device=predictions.device)
    error = target[..., None] - predictions
    loss = torch.maximum(levels * error, (levels - 1.0) * error)
    expanded_mask = mask[..., None].expand_as(loss)
    return loss[expanded_mask].mean()


def distributional_loss(
    outputs: dict[str, torch.Tensor],
    terminal_net_bps: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    config: OverWinerLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    loss_config = config or OverWinerLossConfig()
    expected_shape = outputs["mean_net"].shape
    if terminal_net_bps.shape != expected_shape or valid_mask.shape != expected_shape[:-1]:
        raise ValueError("targets/mask do not match model outputs")
    if not bool(valid_mask.any()):
        raise ValueError("loss batch contains no valid rows")
    clipped = (
        terminal_net_bps.clamp(-loss_config.target_clip_bps, loss_config.target_clip_bps)
        / TARGET_SCALE_BPS
    )
    expanded_mask = valid_mask[..., None].expand_as(clipped)
    # MSE elicits the conditional mean of the explicitly winsorized target.
    mean_loss = F.mse_loss(outputs["mean_net"][expanded_mask], clipped[expanded_mask])
    quantile_loss = _pinball_loss(outputs["net_quantiles"], clipped, expanded_mask)
    positive_target = (terminal_net_bps > 0.0).to(outputs["positive_logits"].dtype)
    goal_target = (terminal_net_bps >= 30.0).to(outputs["goal30_logits"].dtype)
    positive_raw = F.binary_cross_entropy_with_logits(
        outputs["positive_logits"],
        positive_target,
        reduction="none",
    )
    # The second head is a proper conditional probability:
    # P(net >= 30 | net > 0). Training it only on positive rows makes the product
    # P(net > 0) * P(net >= 30 | net > 0) coherent without class-weight distortion.
    goal_raw = F.binary_cross_entropy_with_logits(
        outputs["goal30_logits"], goal_target, reduction="none"
    )
    goal_mask = expanded_mask & (positive_target > 0.5)
    if bool(goal_mask.any()):
        goal_loss = goal_raw[goal_mask].mean()
    else:
        goal_loss = outputs["goal30_logits"].sum() * 0.0
    positive_loss = positive_raw[expanded_mask].mean()
    total = (
        loss_config.mean_weight * mean_loss
        + loss_config.quantile_weight * quantile_loss
        + loss_config.positive_weight * positive_loss
        + loss_config.goal_weight * goal_loss
    )
    return total, {
        "total": float(total.detach()),
        "mean": float(mean_loss.detach()),
        "quantile": float(quantile_loss.detach()),
        "positive_bce": float(positive_loss.detach()),
        "goal30_bce": float(goal_loss.detach()),
    }


def compute_positive_weights(
    terminal_net_bps: np.ndarray,
    valid_rows: np.ndarray,
    threshold_bps: float,
    *,
    maximum: float = 20.0,
) -> np.ndarray:
    values = np.asarray(terminal_net_bps)
    row_mask = np.asarray(valid_rows, dtype=bool)
    if values.ndim != 3 or values.shape[1:] != (
        PAIR_COUNT,
        len(EXIT_HORIZONS_MINUTES),
    ):
        raise ValueError("terminal targets must have shape [time, 10, 4]")
    if row_mask.shape != (len(values),):
        raise ValueError("valid_rows must have shape [time]")
    selected = values[row_mask]
    positives = (selected >= threshold_bps).sum(axis=0).astype("float64")
    negatives = len(selected) - positives
    weights = np.divide(
        negatives,
        positives,
        out=np.full_like(positives, maximum),
        where=positives > 0,
    )
    return np.asarray(np.clip(weights, 1.0, maximum), dtype="float32")


def outputs_to_numpy(outputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    positive_probability = torch.sigmoid(outputs["positive_logits"])
    goal_probability = positive_probability * torch.sigmoid(outputs["goal30_logits"])
    return {
        "mean_net_bps": (outputs["mean_net"].detach().cpu().numpy() * TARGET_SCALE_BPS).astype(
            "float32"
        ),
        "net_quantiles_bps": (
            outputs["net_quantiles"].detach().cpu().numpy() * TARGET_SCALE_BPS
        ).astype("float32"),
        "p_positive": positive_probability.detach().cpu().numpy().astype("float32"),
        "p_net_ge_30": goal_probability.detach().cpu().numpy().astype("float32"),
    }


__all__ = [
    "EXIT_HORIZONS_MINUTES",
    "FEATURE_COUNT",
    "OverWinerLossConfig",
    "OverWinerModelConfig",
    "OverWinerSequenceModel",
    "PAIR_COUNT",
    "QUANTILE_LEVELS",
    "SUPPORTED_ARCHITECTURES",
    "TARGET_SCALE_BPS",
    "compute_positive_weights",
    "distributional_loss",
    "outputs_to_numpy",
]

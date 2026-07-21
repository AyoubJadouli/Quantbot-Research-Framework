from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from quantbot.research.chronos_edge import HORIZON_BARS, STOP_LOSS_BPS, TAKE_PROFIT_BPS

Architecture = Literal["gru", "lstm", "transformer"]
TemporalPooling = Literal["last", "mean", "attention"]
TimeframeFusion = Literal["attention", "concat"]
TIMEFRAME_ORDER = ("1m", "5m", "15m", "1h", "1d", "7d")
SEQUENCE_FIELDS = (
    "open_distance_bps",
    "high_distance_bps",
    "low_distance_bps",
    "close_distance_bps",
    "volume_bps",
    "return_bps",
    "rsi_14",
    "atr_14_bps",
    "ema_9_21_gap_bps",
    "macd_hist_bps",
    "bollinger_z_20",
    "bollinger_width_bps",
    "realized_volatility_14_bps",
    "volume_z_20",
)


@dataclass(frozen=True)
class SequenceModelConfig:
    architecture: Architecture
    input_size: int = len(SEQUENCE_FIELDS)
    hidden_size: int = 64
    recurrent_layers: int = 2
    transformer_layers: int = 2
    attention_heads: int = 4
    feedforward_size: int = 128
    dropout: float = 0.15
    symbol_embedding_size: int = 8
    temporal_pooling: TemporalPooling = "last"
    timeframe_fusion: TimeframeFusion = "attention"
    bidirectional: bool = False
    separate_timeframe_encoders: bool = False
    residual_connection: bool = False
    seed: int = 20260701


@dataclass(frozen=True)
class SequenceTrainingConfig:
    epochs: int = 8
    batch_size: int = 512
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    patience: int = 2
    training_stride: int = 3
    gradient_clip: float = 1.0
    seed: int = 20260701


@dataclass
class RobustTensorScaler:
    median: np.ndarray
    scale: np.ndarray
    clip: float = 12.0

    @classmethod
    def fit(cls, values: np.ndarray) -> RobustTensorScaler:
        flattened = values.transpose(1, 3, 0, 2).reshape(values.shape[1], values.shape[3], -1)
        median = np.median(flattened, axis=2).astype("float32")
        lower = np.quantile(flattened, 0.25, axis=2).astype("float32")
        upper = np.quantile(flattened, 0.75, axis=2).astype("float32")
        scale = upper - lower
        scale[scale < 1e-6] = 1.0
        return cls(median=median, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        normalized = (values - self.median[None, :, None, :]) / self.scale[None, :, None, :]
        return np.clip(normalized, -self.clip, self.clip).astype("float32")

    def to_dict(self) -> dict[str, Any]:
        return {
            "median": self.median.tolist(),
            "scale": self.scale.tolist(),
            "clip": self.clip,
        }


def tensor_feature_columns(lags: int = 5) -> list[str]:
    columns: list[str] = []
    for timeframe in TIMEFRAME_ORDER:
        for lag in range(lags, 0, -1):
            columns.extend(f"{timeframe}_lag{lag}_{field}" for field in SEQUENCE_FIELDS)
    return columns


def frame_to_tensor(frame: pd.DataFrame, lags: int = 5) -> np.ndarray:
    values = frame[tensor_feature_columns(lags)].to_numpy(dtype="float32", copy=True)
    return values.reshape(len(frame), len(TIMEFRAME_ORDER), lags, len(SEQUENCE_FIELDS))


def _category_index(values: pd.Series, categories: tuple[int, ...]) -> np.ndarray:
    mapping = {value: index for index, value in enumerate(categories)}
    return values.map(mapping).fillna(0).to_numpy(dtype="int64", copy=True)


class MultiTaskSequenceDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        values: np.ndarray,
        symbol_mapping: dict[str, int],
    ) -> None:
        self.values = torch.from_numpy(values)
        self.viable = torch.from_numpy(frame["oracle_viable"].to_numpy(dtype="float32"))
        self.horizon = torch.from_numpy(_category_index(frame["oracle_horizon_bars"], HORIZON_BARS))
        self.take_profit = torch.from_numpy(
            _category_index(frame["oracle_tp_bps"], TAKE_PROFIT_BPS)
        )
        self.stop_loss = torch.from_numpy(_category_index(frame["oracle_sl_bps"], STOP_LOSS_BPS))
        self.future_max = torch.from_numpy(
            frame["future_max_bps_in_interval"].to_numpy(dtype="float32") / 100.0
        )
        self.net = torch.from_numpy(frame["oracle_net_bps"].to_numpy(dtype="float32") / 100.0)
        self.symbol = torch.tensor(
            [symbol_mapping[str(symbol)] for symbol in frame["symbol"]], dtype=torch.long
        )

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "x": self.values[index],
            "symbol": self.symbol[index],
            "viable": self.viable[index],
            "horizon": self.horizon[index],
            "take_profit": self.take_profit[index],
            "stop_loss": self.stop_loss[index],
            "future_max": self.future_max[index],
            "net": self.net[index],
        }


class MultiTimeframeSequenceModel(nn.Module):
    def __init__(self, config: SequenceModelConfig, symbol_count: int) -> None:
        super().__init__()
        torch.manual_seed(config.seed)
        self.config = config
        self.input_projection = nn.Linear(config.input_size, config.hidden_size)
        self.timeframe_embedding = nn.Embedding(len(TIMEFRAME_ORDER), config.hidden_size)
        self.position_embedding = nn.Parameter(torch.zeros(1, 1, 5, config.hidden_size))
        recurrent_output_size = config.hidden_size * (2 if config.bidirectional else 1)

        def recurrent(kind: Architecture) -> nn.Module:
            recurrent_type = nn.GRU if kind == "gru" else nn.LSTM
            return recurrent_type(
                config.hidden_size,
                config.hidden_size,
                num_layers=config.recurrent_layers,
                batch_first=True,
                dropout=config.dropout if config.recurrent_layers > 1 else 0.0,
                bidirectional=config.bidirectional,
            )

        if config.architecture == "gru":
            if config.separate_timeframe_encoders:
                self.encoders: nn.Module | nn.ModuleList = nn.ModuleList(
                    [recurrent("gru") for _ in TIMEFRAME_ORDER]
                )
            else:
                self.encoders = recurrent("gru")
        elif config.architecture == "lstm":
            if config.separate_timeframe_encoders:
                self.encoders = nn.ModuleList([recurrent("lstm") for _ in TIMEFRAME_ORDER])
            else:
                self.encoders = recurrent("lstm")
        elif config.architecture == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=config.hidden_size,
                nhead=config.attention_heads,
                dim_feedforward=config.feedforward_size,
                dropout=config.dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.encoders = nn.TransformerEncoder(
                layer, config.transformer_layers, enable_nested_tensor=False
            )
        else:
            raise ValueError(f"unsupported architecture: {config.architecture}")
        self.temporal_score = nn.Linear(recurrent_output_size, 1)
        self.encoder_output_projection = nn.Linear(recurrent_output_size, config.hidden_size)
        self.encoder_norm = nn.LayerNorm(config.hidden_size)
        self.timeframe_score = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.Tanh(),
            nn.Linear(config.hidden_size // 2, 1),
        )
        self.concat_fusion = nn.Linear(
            len(TIMEFRAME_ORDER) * config.hidden_size, config.hidden_size
        )
        self.symbol_embedding = nn.Embedding(symbol_count, config.symbol_embedding_size)
        trunk_size = config.hidden_size + config.symbol_embedding_size
        self.trunk = nn.Sequential(
            nn.Linear(trunk_size, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.viability_head = nn.Linear(128, 1)
        self.horizon_head = nn.Linear(128, len(HORIZON_BARS))
        self.take_profit_head = nn.Linear(128, len(TAKE_PROFIT_BPS))
        self.stop_loss_head = nn.Linear(128, len(STOP_LOSS_BPS))
        self.future_max_head = nn.Linear(128, 1)
        self.net_head = nn.Linear(128, 1)

    def _pool_recurrent_output(
        self,
        output: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.temporal_pooling == "mean":
            return output.mean(dim=1)
        if self.config.temporal_pooling == "attention":
            weights = torch.softmax(self.temporal_score(output).squeeze(-1), dim=1)
            return (output * weights.unsqueeze(-1)).sum(dim=1)
        if self.config.bidirectional:
            return torch.cat([hidden[-2], hidden[-1]], dim=1)
        return hidden[-1]

    def _run_recurrent(self, encoder: nn.Module, branches: torch.Tensor) -> torch.Tensor:
        result = encoder(branches)
        output = result[0]
        hidden = result[1][0] if self.config.architecture == "lstm" else result[1]
        return self._pool_recurrent_output(output, hidden)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        batch, timeframes, lags, _ = x.shape
        projected = self.input_projection(x)
        ids = torch.arange(timeframes, device=x.device)
        projected = projected + self.timeframe_embedding(ids)[None, :, None, :]
        projected = projected + self.position_embedding[:, :, :lags, :]
        if self.config.architecture in ("gru", "lstm"):
            if self.config.separate_timeframe_encoders:
                if not isinstance(self.encoders, nn.ModuleList):
                    raise RuntimeError("separate encoder contract mismatch")
                encoded = torch.stack(
                    [
                        self._run_recurrent(self.encoders[index], projected[:, index])
                        for index in range(timeframes)
                    ],
                    dim=1,
                )
            else:
                branches = projected.reshape(batch * timeframes, lags, -1)
                encoded = self._run_recurrent(self.encoders, branches).reshape(
                    batch, timeframes, -1
                )
            encoded = self.encoder_output_projection(encoded)
        else:
            branches = projected.reshape(batch * timeframes, lags, -1)
            encoded = self.encoders(branches).mean(dim=1).reshape(batch, timeframes, -1)
        if self.config.residual_connection:
            encoded = encoded + projected.mean(dim=2)
        return self.encoder_norm(encoded)

    def forward(self, x: torch.Tensor, symbol: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self._encode(x)
        if self.config.timeframe_fusion == "concat":
            fused = self.concat_fusion(encoded.flatten(start_dim=1))
            weights = torch.full(
                (len(encoded), len(TIMEFRAME_ORDER)),
                1.0 / len(TIMEFRAME_ORDER),
                device=encoded.device,
            )
        else:
            weights = torch.softmax(self.timeframe_score(encoded).squeeze(-1), dim=1)
            fused = (encoded * weights.unsqueeze(-1)).sum(dim=1)
        representation = self.trunk(torch.cat([fused, self.symbol_embedding(symbol)], dim=1))
        return {
            "viability_logit": self.viability_head(representation).squeeze(-1),
            "horizon_logits": self.horizon_head(representation),
            "take_profit_logits": self.take_profit_head(representation),
            "stop_loss_logits": self.stop_loss_head(representation),
            "future_max": self.future_max_head(representation).squeeze(-1),
            "net": self.net_head(representation).squeeze(-1),
            "timeframe_weights": weights,
        }


def multitask_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    viability = F.binary_cross_entropy_with_logits(outputs["viability_logit"], batch["viable"])
    viable = batch["viable"] > 0.5
    if viable.any():
        horizon = F.cross_entropy(outputs["horizon_logits"][viable], batch["horizon"][viable])
        take_profit = F.cross_entropy(
            outputs["take_profit_logits"][viable], batch["take_profit"][viable]
        )
        stop_loss = F.cross_entropy(outputs["stop_loss_logits"][viable], batch["stop_loss"][viable])
        future_max = F.smooth_l1_loss(outputs["future_max"][viable], batch["future_max"][viable])
    else:
        horizon = take_profit = stop_loss = future_max = viability.new_tensor(0.0)
    net = F.smooth_l1_loss(outputs["net"], batch["net"])
    total = viability + 0.25 * (horizon + take_profit + stop_loss) + 0.10 * (future_max + net)
    parts = {
        "total": float(total.detach()),
        "viability": float(viability.detach()),
        "horizon": float(horizon.detach()),
        "take_profit": float(take_profit.detach()),
        "stop_loss": float(stop_loss.detach()),
        "future_max": float(future_max.detach()),
        "net": float(net.detach()),
    }
    return total, parts


def model_metadata(model: MultiTimeframeSequenceModel) -> dict[str, Any]:
    return {
        "config": asdict(model.config),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }

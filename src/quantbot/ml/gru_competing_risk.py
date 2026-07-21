from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from quantbot.ml.multitimeframe_sequence import (
    MultiTimeframeSequenceModel,
    SequenceModelConfig,
)

NET_TARGET_BPS = (30, 45, 60, 80)
GROSS_STOP_BPS = (20, 30, 40, 60)
HORIZON_BARS = (3, 6, 9, 12)
OUTCOME_NAMES = ("target", "stop", "timeout")


@dataclass(frozen=True)
class PolicySpec:
    net_target_bps: int
    gross_stop_bps: int
    horizon_bars: int


POLICIES = tuple(
    PolicySpec(target, stop, horizon)
    for horizon in HORIZON_BARS
    for target in NET_TARGET_BPS
    for stop in GROSS_STOP_BPS
)


@dataclass(frozen=True)
class EntryRule:
    target_probability: float
    maximum_stop_probability: float
    minimum_expected_net_bps: float
    risk_penalty: float


def policy_outcome_columns() -> list[str]:
    return [f"policy_outcome_{index}" for index in range(len(POLICIES))]


def timeout_return_columns() -> list[str]:
    return [f"timeout_net_{horizon}" for horizon in HORIZON_BARS]


def add_competing_risk_labels(
    frame: pd.DataFrame,
    round_trip_cost_bps: float = 20.0,
) -> pd.DataFrame:
    """Add executable target/stop/timeout labels to one symbol's ordered 5m frame."""
    out = frame.sort_values("timestamp").copy()
    entry = out["open"].astype(float).shift(-1).to_numpy()
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    future_high = np.column_stack(
        [high.shift(-offset).to_numpy() for offset in range(1, max(HORIZON_BARS) + 1)]
    )
    future_low = np.column_stack(
        [low.shift(-offset).to_numpy() for offset in range(1, max(HORIZON_BARS) + 1)]
    )
    future_close = np.column_stack(
        [close.shift(-offset).to_numpy() for offset in range(1, max(HORIZON_BARS) + 1)]
    )
    valid = np.isfinite(entry) & np.isfinite(future_close[:, -1]) & (entry > 0)
    sentinel = max(HORIZON_BARS) + 1

    first_targets: dict[int, np.ndarray] = {}
    for net_target in NET_TARGET_BPS:
        gross_target = net_target + round_trip_cost_bps
        hits = future_high >= entry[:, None] * (1.0 + gross_target / 10_000.0)
        first_targets[net_target] = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, sentinel)
    first_stops: dict[int, np.ndarray] = {}
    for gross_stop in GROSS_STOP_BPS:
        hits = future_low <= entry[:, None] * (1.0 - gross_stop / 10_000.0)
        first_stops[gross_stop] = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, sentinel)

    for horizon in HORIZON_BARS:
        timeout_net = (future_close[:, horizon - 1] / entry - 1.0) * 10_000.0 - round_trip_cost_bps
        out[f"timeout_net_{horizon}"] = np.where(valid, timeout_net, np.nan).astype("float32")

    for index, policy in enumerate(POLICIES):
        target_bar = first_targets[policy.net_target_bps]
        stop_bar = first_stops[policy.gross_stop_bps]
        target_first = (target_bar <= policy.horizon_bars) & (target_bar < stop_bar)
        # A same-candle collision is conservatively a stop.
        stop_first = (stop_bar <= policy.horizon_bars) & (stop_bar <= target_bar)
        outcome = np.where(target_first, 0, np.where(stop_first, 1, 2)).astype("int8")
        out[f"policy_outcome_{index}"] = np.where(valid, outcome, -1).astype("int8")
    return out


class CompetingRiskSequenceDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        values: np.ndarray,
        symbol_mapping: dict[str, int],
    ) -> None:
        self.values = torch.from_numpy(values)
        self.outcomes = torch.from_numpy(
            frame[policy_outcome_columns()].to_numpy(dtype="int64", copy=True)
        )
        self.timeout_returns = torch.from_numpy(
            frame[timeout_return_columns()].to_numpy(dtype="float32", copy=True) / 100.0
        )
        self.symbol = torch.tensor(
            [symbol_mapping[str(symbol)] for symbol in frame["symbol"]], dtype=torch.long
        )

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "x": self.values[index],
            "symbol": self.symbol[index],
            "outcomes": self.outcomes[index],
            "timeout_returns": self.timeout_returns[index],
        }


class GRUCompetingRiskModel(MultiTimeframeSequenceModel):
    def __init__(self, config: SequenceModelConfig, symbol_count: int) -> None:
        if config.architecture != "gru":
            raise ValueError("competing-risk model requires architecture='gru'")
        super().__init__(config, symbol_count)
        del self.viability_head
        del self.horizon_head
        del self.take_profit_head
        del self.stop_loss_head
        del self.future_max_head
        del self.net_head
        self.outcome_head = nn.Linear(128, len(POLICIES) * len(OUTCOME_NAMES))
        self.timeout_return_head = nn.Linear(128, len(HORIZON_BARS))

    def forward(self, x: torch.Tensor, symbol: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self._encode(x)
        if self.config.timeframe_fusion == "concat":
            fused = self.concat_fusion(encoded.flatten(start_dim=1))
            weights = torch.full(
                (len(encoded), len(encoded[0])),
                1.0 / len(encoded[0]),
                device=encoded.device,
            )
        else:
            weights = torch.softmax(self.timeframe_score(encoded).squeeze(-1), dim=1)
            fused = (encoded * weights.unsqueeze(-1)).sum(dim=1)
        representation = self.trunk(torch.cat([fused, self.symbol_embedding(symbol)], dim=1))
        return {
            "outcome_logits": self.outcome_head(representation).reshape(
                -1, len(POLICIES), len(OUTCOME_NAMES)
            ),
            "timeout_returns": self.timeout_return_head(representation),
            "timeframe_weights": weights,
        }


def competing_risk_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    timeout_weight: float = 0.15,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = outputs["outcome_logits"].reshape(-1, len(OUTCOME_NAMES))
    outcomes = batch["outcomes"].reshape(-1)
    classification = F.cross_entropy(logits, outcomes, label_smoothing=label_smoothing)
    timeout = F.smooth_l1_loss(outputs["timeout_returns"], batch["timeout_returns"])
    total = classification + timeout_weight * timeout
    return total, {
        "total": float(total.detach()),
        "classification": float(classification.detach()),
        "timeout": float(timeout.detach()),
    }


def select_dynamic_policies(
    probabilities: np.ndarray,
    timeout_returns_bps: np.ndarray,
    rule: EntryRule,
    round_trip_cost_bps: float = 20.0,
) -> dict[str, np.ndarray]:
    if probabilities.ndim != 3 or probabilities.shape[1:] != (
        len(POLICIES),
        len(OUTCOME_NAMES),
    ):
        raise ValueError("probabilities must have shape [rows, policies, 3]")
    target = np.array([policy.net_target_bps for policy in POLICIES], dtype="float32")
    stop_loss = np.array(
        [policy.gross_stop_bps + round_trip_cost_bps for policy in POLICIES],
        dtype="float32",
    )
    horizon_position = np.array(
        [HORIZON_BARS.index(policy.horizon_bars) for policy in POLICIES], dtype="int64"
    )
    timeout = timeout_returns_bps[:, horizon_position]
    expected = (
        probabilities[:, :, 0] * target[None, :]
        - probabilities[:, :, 1] * stop_loss[None, :]
        + probabilities[:, :, 2] * timeout
    )
    score = expected - rule.risk_penalty * probabilities[:, :, 1] * stop_loss[None, :]
    allowed = (
        (probabilities[:, :, 0] >= rule.target_probability)
        & (probabilities[:, :, 1] <= rule.maximum_stop_probability)
        & (expected >= rule.minimum_expected_net_bps)
    )
    score = np.where(allowed, score, -np.inf)
    selected = np.argmax(score, axis=1)
    accepted = np.isfinite(score[np.arange(len(score)), selected])
    selected_probability = probabilities[np.arange(len(probabilities)), selected]
    return {
        "accepted": accepted,
        "policy_index": selected,
        "target_probability": selected_probability[:, 0],
        "stop_probability": selected_probability[:, 1],
        "timeout_probability": selected_probability[:, 2],
        "expected_net_bps": expected[np.arange(len(expected)), selected],
        "conservative_score_bps": score[np.arange(len(score)), selected],
    }


def prediction_frame(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    timeout_returns_bps: np.ndarray,
    rule: EntryRule,
    round_trip_cost_bps: float = 20.0,
) -> pd.DataFrame:
    selected = select_dynamic_policies(
        probabilities, timeout_returns_bps, rule, round_trip_cost_bps
    )
    predictions = frame[["timestamp", "symbol"]].reset_index(drop=True).copy()
    for name, values in selected.items():
        predictions[name] = values
    policies = np.asarray(POLICIES, dtype=object)[selected["policy_index"]]
    predictions["net_target_bps"] = [policy.net_target_bps for policy in policies]
    predictions["gross_stop_bps"] = [policy.gross_stop_bps for policy in policies]
    predictions["horizon_bars"] = [policy.horizon_bars for policy in policies]
    return predictions


def backtest_dynamic_predictions(
    predictions: pd.DataFrame,
    candles: dict[str, pd.DataFrame],
    round_trip_cost_bps: float = 20.0,
    starting_cash: float = 100.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    accepted = predictions[predictions["accepted"]].copy()
    accepted = accepted.sort_values(
        ["timestamp", "conservative_score_bps"], ascending=[True, False]
    )
    positions = {
        symbol: frame.sort_values("timestamp").reset_index(drop=True)
        for symbol, frame in candles.items()
    }
    timestamp_to_index = {
        symbol: {
            pd.Timestamp(timestamp): index for index, timestamp in enumerate(frame["timestamp"])
        }
        for symbol, frame in positions.items()
    }
    cash = starting_cash
    high_water = starting_cash
    max_drawdown = 0.0
    available_after = pd.Timestamp("1900-01-01", tz="UTC")
    trades: list[dict[str, Any]] = []
    for timestamp, candidates in accepted.groupby("timestamp", sort=True):
        timestamp = pd.Timestamp(timestamp)
        if timestamp <= available_after:
            continue
        candidate = candidates.iloc[0]
        symbol = str(candidate["symbol"])
        frame = positions[symbol]
        index = timestamp_to_index[symbol].get(timestamp)
        horizon = int(candidate["horizon_bars"])
        if index is None or index + horizon >= len(frame):
            continue
        entry_index = index + 1
        entry_price = float(frame.iloc[entry_index]["open"])
        net_target = float(candidate["net_target_bps"])
        gross_stop = float(candidate["gross_stop_bps"])
        target_price = entry_price * (1.0 + (net_target + round_trip_cost_bps) / 10_000.0)
        stop_price = entry_price * (1.0 - gross_stop / 10_000.0)
        exit_index = index + horizon
        exit_price = float(frame.iloc[exit_index]["close"])
        reason = "timeout"
        for offset in range(1, horizon + 1):
            bar = frame.iloc[index + offset]
            if float(bar["low"]) <= stop_price:
                exit_index = index + offset
                exit_price = stop_price
                reason = "stop"
                break
            if float(bar["high"]) >= target_price:
                exit_index = index + offset
                exit_price = target_price
                reason = "target"
                break
        gross_bps = (exit_price / entry_price - 1.0) * 10_000.0
        net_bps = gross_bps - round_trip_cost_bps
        previous_cash = cash
        cash *= 1.0 + net_bps / 10_000.0
        high_water = max(high_water, cash)
        max_drawdown = max(max_drawdown, (high_water - cash) / high_water * 10_000.0)
        exit_timestamp = pd.Timestamp(frame.iloc[exit_index]["timestamp"])
        available_after = exit_timestamp
        trades.append(
            {
                "symbol": symbol,
                "signal_time": timestamp,
                "entry_time": frame.iloc[entry_index]["timestamp"],
                "exit_time": exit_timestamp,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "net_target_bps": net_target,
                "gross_stop_bps": gross_stop,
                "horizon_minutes": horizon * 5,
                "target_probability": float(candidate["target_probability"]),
                "stop_probability": float(candidate["stop_probability"]),
                "expected_net_bps": float(candidate["expected_net_bps"]),
                "gross_bps": gross_bps,
                "net_bps": net_bps,
                "reason": reason,
                "pnl_quote": cash - previous_cash,
                "equity": cash,
            }
        )
    trade_frame = pd.DataFrame(trades)
    net = trade_frame.get("net_bps", pd.Series(dtype=float))
    goal_wins = net >= 30.0 - 1e-6
    summary = {
        "starting_cash": starting_cash,
        "ending_cash": cash,
        "total_return_bps": (cash / starting_cash - 1.0) * 10_000.0,
        "max_drawdown_bps": max_drawdown,
        "trades": len(trade_frame),
        "wins_at_least_30bps": int(goal_wins.sum()),
        "win_rate_at_least_30bps": float(goal_wins.mean()) if len(net) else 0.0,
        "profitable_trade_rate": float((net > 0.0).mean()) if len(net) else 0.0,
        "average_net_bps": float(net.mean()) if len(net) else 0.0,
        "median_net_bps": float(net.median()) if len(net) else 0.0,
        "fees_bps_total": len(trade_frame) * round_trip_cost_bps,
    }
    return summary, trade_frame


def policy_metadata() -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "net_target_bps": policy.net_target_bps,
            "gross_stop_bps": policy.gross_stop_bps,
            "net_stop_bps": -(policy.gross_stop_bps + 20),
            "horizon_minutes": policy.horizon_bars * 5,
        }
        for index, policy in enumerate(POLICIES)
    ]

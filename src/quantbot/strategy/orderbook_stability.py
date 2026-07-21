from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from typing import Any

import pandas as pd

from quantbot.domain.signals import SignalProposal, SignalSide


ORDERBOOK_STABILITY_COLUMNS = [
    "bid_price",
    "ask_price",
    "bid_qty",
    "ask_qty",
    "relative_spread_bps",
    "top_bid_qty",
    "top_ask_qty",
    "depth_imbalance",
    "microprice",
    "order_flow_imbalance",
]


@dataclass(frozen=True)
class OrderBookStabilityConfig:
    buy_offset_bps: Decimal = Decimal("20")
    take_profit_bps: Decimal = Decimal("40")
    stable_phase_range_bps: Decimal = Decimal("50")
    horizon_hours: int = 4
    universe_size: int = 10
    min_stability_probability: Decimal = Decimal("0.65")
    min_exit_probability: Decimal = Decimal("0.60")
    min_pair_score: Decimal = Decimal("0.55")
    max_relative_spread_bps: Decimal = Decimal("20")
    max_depth_imbalance_abs: Decimal = Decimal("0.80")
    min_top_depth_qty: Decimal = Decimal("0")


@dataclass(frozen=True)
class PairCandidate:
    symbol: str
    score: Decimal
    stability_probability: Decimal
    exit_probability: Decimal
    expected_range_bps: Decimal
    reasons: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        return not self.reasons


class OrderBookStabilityStrategy:
    """Research-only order-book stability strategy.

    The strategy consumes order-book-only features plus validated model output
    columns. It emits signal proposals only; execution remains with paper-only
    approval and broker layers.
    """

    strategy_id = "orderbook_stability_dl_research_v1"

    def __init__(self, config: OrderBookStabilityConfig, symbol: str, model: Any | None = None) -> None:
        self.config = config
        self.symbol = symbol
        self.model = model
        self._proposed_entry_price: Decimal | None = None
        self._entry_price: Decimal | None = None
        self._entry_timestamp: datetime | None = None

    def _timestamp(self, row: pd.Series) -> datetime:
        if "timestamp" in row:
            return datetime.fromisoformat(str(row["timestamp"])).astimezone(timezone.utc)
        return datetime.now(timezone.utc)

    def _decimal(self, value: object, default: Decimal = Decimal("0")) -> Decimal:
        try:
            if value is None or pd.isna(value):
                return default
            return Decimal(str(value))
        except (InvalidOperation, ValueError):
            return default

    def _hash_features(self, row: pd.Series) -> str:
        payload = {column: str(self._decimal(row.get(column), Decimal("0"))) for column in ORDERBOOK_STABILITY_COLUMNS}
        payload.update(
            {
                "buy_offset_bps": str(self.config.buy_offset_bps),
                "take_profit_bps": str(self.config.take_profit_bps),
                "stable_phase_range_bps": str(self.config.stable_phase_range_bps),
                "horizon_hours": self.config.horizon_hours,
            }
        )
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _model_outputs(self, row: pd.Series) -> dict[str, Decimal]:
        outputs: dict[str, Decimal] = {
            "stability_probability": self._decimal(row.get("_lob_stability_probability"), Decimal("-1")),
            "exit_probability": self._decimal(row.get("_lob_exit_probability"), Decimal("-1")),
            "pair_score": self._decimal(row.get("_lob_pair_score"), Decimal("-1")),
            "expected_range_bps": self._decimal(row.get("_lob_expected_range_bps"), Decimal("0")),
        }
        if (
            outputs["stability_probability"] >= 0
            and outputs["exit_probability"] >= 0
            and outputs["pair_score"] >= 0
        ):
            return outputs
        if self.model is None:
            return outputs
        prediction = self.model.predict_frame(pd.DataFrame([row.to_dict()]))
        if isinstance(prediction, pd.DataFrame):
            first = prediction.iloc[0]
            outputs["stability_probability"] = self._decimal(first.get("stability_probability"), outputs["stability_probability"])
            outputs["exit_probability"] = self._decimal(first.get("exit_probability"), outputs["exit_probability"])
            outputs["pair_score"] = self._decimal(first.get("pair_score"), outputs["pair_score"])
            outputs["expected_range_bps"] = self._decimal(first.get("expected_range_bps"), outputs["expected_range_bps"])
        elif isinstance(prediction, dict):
            outputs["stability_probability"] = self._decimal(prediction.get("stability_probability"), outputs["stability_probability"])
            outputs["exit_probability"] = self._decimal(prediction.get("exit_probability"), outputs["exit_probability"])
            outputs["pair_score"] = self._decimal(prediction.get("pair_score"), outputs["pair_score"])
            outputs["expected_range_bps"] = self._decimal(prediction.get("expected_range_bps"), outputs["expected_range_bps"])
        else:
            probability = self._decimal(prediction[0] if len(prediction) else None, Decimal("-1"))
            outputs["stability_probability"] = probability
            outputs["exit_probability"] = probability
            outputs["pair_score"] = probability
        return outputs

    def _book_mid(self, row: pd.Series) -> Decimal:
        bid = self._decimal(row.get("bid_price"), Decimal("0"))
        ask = self._decimal(row.get("ask_price"), Decimal("0"))
        if bid <= 0 or ask <= 0 or ask < bid:
            return Decimal("0")
        return (bid + ask) / Decimal("2")

    def _reference_price(self, row: pd.Series) -> Decimal:
        model_price = self._decimal(row.get("_lob_stable_price"), Decimal("0"))
        return model_price if model_price > 0 else self._book_mid(row)

    def _orderbook_reasons(self, row: pd.Series) -> list[str]:
        reasons: list[str] = []
        if bool(row.get("stale_flag", False)):
            reasons.append("stale_data")
        if bool(row.get("gap_flag", False)):
            reasons.append("sequence_gap_or_missing_data")
        if self._book_mid(row) <= 0:
            reasons.append("invalid_top_of_book")
        spread = self._decimal(row.get("relative_spread_bps"), Decimal("9999"))
        if spread > self.config.max_relative_spread_bps:
            reasons.append("spread_above_threshold")
        depth_imbalance = abs(self._decimal(row.get("depth_imbalance"), Decimal("0")))
        if depth_imbalance > self.config.max_depth_imbalance_abs:
            reasons.append("depth_imbalance_above_threshold")
        bid_qty = self._decimal(row.get("top_bid_qty", row.get("bid_qty")), Decimal("0"))
        ask_qty = self._decimal(row.get("top_ask_qty", row.get("ask_qty")), Decimal("0"))
        if bid_qty < self.config.min_top_depth_qty or ask_qty < self.config.min_top_depth_qty:
            reasons.append("insufficient_top_depth")
        return reasons

    def evaluate_candidate(self, row: pd.Series) -> PairCandidate:
        symbol = str(row.get("symbol", self.symbol))
        outputs = self._model_outputs(row)
        stability = outputs["stability_probability"]
        exit_probability = outputs["exit_probability"]
        pair_score = outputs["pair_score"]
        expected_range = outputs["expected_range_bps"]
        reasons = self._orderbook_reasons(row)
        if bool(row.get("_lob_model_ready", True)) is not True:
            reasons.append("model_not_ready")
        if stability < self.config.min_stability_probability:
            reasons.append("stability_probability_below_threshold")
        if exit_probability < self.config.min_exit_probability:
            reasons.append("exit_probability_below_threshold")
        if pair_score < self.config.min_pair_score:
            reasons.append("pair_score_below_threshold")
        if expected_range < self.config.stable_phase_range_bps:
            reasons.append("expected_stable_range_below_50bps")
        range_boost = min(Decimal("1"), expected_range / self.config.stable_phase_range_bps)
        score = pair_score * stability * exit_probability * range_boost
        return PairCandidate(symbol, score, stability, exit_probability, expected_range, tuple(reasons))

    def rank_pairs(self, frame: pd.DataFrame) -> list[PairCandidate]:
        candidates = [self.evaluate_candidate(row) for _, row in frame.head(self.config.universe_size).iterrows()]
        return sorted(candidates, key=lambda item: (item.eligible, item.score), reverse=True)

    def select_pair(self, frame: pd.DataFrame) -> PairCandidate | None:
        ranked = self.rank_pairs(frame)
        return ranked[0] if ranked and ranked[0].eligible else None

    def _entry_signal(self, row: pd.Series, ts: datetime, feature_hash: str) -> SignalProposal:
        candidate = self.evaluate_candidate(row)
        if not candidate.eligible:
            return SignalProposal(
                self.symbol,
                SignalSide.HOLD,
                ts,
                Decimal("0"),
                Decimal("0"),
                "abstain",
                self.strategy_id,
                abstain=True,
                abstention_reasons=candidate.reasons,
                features_hash=feature_hash,
            )
        reference_price = self._reference_price(row)
        limit_price = reference_price * (Decimal("1") - self.config.buy_offset_bps / Decimal("10000"))
        self._proposed_entry_price = limit_price
        return SignalProposal(
            self.symbol,
            SignalSide.BUY,
            ts,
            candidate.expected_range_bps,
            min(Decimal("0.95"), candidate.score),
            (
                f"paper entry proposal: stable_price={reference_price} "
                f"limit_buy_offset_bps={self.config.buy_offset_bps} "
                f"limit_buy_price={limit_price}"
            ),
            self.strategy_id,
            features_hash=feature_hash,
        )

    def _position_signal(self, row: pd.Series, ts: datetime, feature_hash: str) -> SignalProposal:
        fill_price = self._decimal(row.get("_lob_entry_price", row.get("position_entry_price")), Decimal("0"))
        if fill_price <= 0 and self._entry_price is None:
            fill_price = self._proposed_entry_price or Decimal("0")
        if fill_price <= 0 and self._entry_price is not None:
            fill_price = self._entry_price
        if fill_price <= 0:
            return SignalProposal(
                self.symbol,
                SignalSide.HOLD,
                ts,
                Decimal("0"),
                Decimal("0"),
                "abstain",
                self.strategy_id,
                abstain=True,
                abstention_reasons=("missing_entry_price",),
                features_hash=feature_hash,
            )
        if self._entry_price is None:
            self._entry_price = fill_price
            self._entry_timestamp = ts
        target_price = self._entry_price * (Decimal("1") + self.config.take_profit_bps / Decimal("10000"))
        mid = self._book_mid(row)
        outputs = self._model_outputs(row)
        exit_probability = outputs["exit_probability"]
        if exit_probability < self.config.min_exit_probability:
            return SignalProposal(
                self.symbol,
                SignalSide.HOLD,
                ts,
                Decimal("0"),
                Decimal("0"),
                "abstain",
                self.strategy_id,
                abstain=True,
                abstention_reasons=("exit_probability_below_threshold",),
                features_hash=feature_hash,
            )
        if mid >= target_price:
            self._entry_price = None
            self._entry_timestamp = None
            self._proposed_entry_price = None
            return SignalProposal(
                self.symbol,
                SignalSide.SELL,
                ts,
                self.config.take_profit_bps,
                min(Decimal("0.95"), exit_probability),
                f"paper exit proposal: target_price={target_price} take_profit_bps={self.config.take_profit_bps}",
                self.strategy_id,
                features_hash=feature_hash,
            )
        if self._entry_timestamp is not None and ts - self._entry_timestamp >= timedelta(hours=self.config.horizon_hours):
            return SignalProposal(
                self.symbol,
                SignalSide.HOLD,
                ts,
                Decimal("0"),
                Decimal("0"),
                "abstain",
                self.strategy_id,
                abstain=True,
                abstention_reasons=("four_hour_horizon_elapsed_without_target",),
                features_hash=feature_hash,
            )
        return SignalProposal(
            self.symbol,
            SignalSide.HOLD,
            ts,
            Decimal("0"),
            min(Decimal("0.95"), exit_probability),
            "hold: waiting for 4h target window",
            self.strategy_id,
            features_hash=feature_hash,
        )

    def propose(self, row: pd.Series, has_position: bool) -> SignalProposal:
        ts = self._timestamp(row)
        feature_hash = self._hash_features(row)
        if not has_position:
            self._entry_price = None
            self._entry_timestamp = None
            return self._entry_signal(row, ts, feature_hash)
        return self._position_signal(row, ts, feature_hash)

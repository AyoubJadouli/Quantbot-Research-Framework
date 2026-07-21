from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from hashlib import sha256
from typing import Any

import pandas as pd

from quantbot.domain.signals import SignalProposal, SignalSide

AEGIS_FLOW_MODEL_COLUMNS = (
    "_aegis_p_entry_fill",
    "_aegis_p_take_profit_first",
    "_aegis_p_stop_first",
    "_aegis_p_timeout",
    "_aegis_expected_timeout_bps",
    "_aegis_mfe_q50_bps",
    "_aegis_mae_q95_bps",
    "_aegis_uncertainty",
)


@dataclass(frozen=True)
class AegisFlowConfig:
    entry_offset_bps: Decimal = Decimal("20")
    default_take_profit_bps: Decimal = Decimal("40")
    default_stop_loss_bps: Decimal = Decimal("35")
    minimum_take_profit_bps: Decimal = Decimal("30")
    maximum_take_profit_bps: Decimal = Decimal("120")
    minimum_stop_loss_bps: Decimal = Decimal("15")
    maximum_stop_loss_bps: Decimal = Decimal("80")
    hard_stop_bps: Decimal = Decimal("80")
    estimated_round_trip_cost_bps: Decimal = Decimal("20")
    minimum_net_edge_bps: Decimal = Decimal("5")
    minimum_expected_utility_bps: Decimal = Decimal("2")
    minimum_entry_fill_probability: Decimal = Decimal("0.55")
    minimum_take_profit_probability: Decimal = Decimal("0.65")
    maximum_uncertainty: Decimal = Decimal("0.25")
    emergency_stop_probability: Decimal = Decimal("0.70")
    maximum_relative_spread_bps: Decimal = Decimal("20")
    maximum_depth_imbalance_abs: Decimal = Decimal("0.85")
    priority_ticks: int = 1
    maximum_priority_concession_bps: Decimal = Decimal("5")
    probability_sum_tolerance: Decimal = Decimal("0.02")
    universe_size: int = 10


@dataclass(frozen=True)
class AegisFlowModelOutput:
    entry_fill_probability: Decimal
    take_profit_first_probability: Decimal
    stop_first_probability: Decimal
    timeout_probability: Decimal
    expected_timeout_bps: Decimal
    mfe_q50_bps: Decimal
    mae_q95_bps: Decimal
    uncertainty: Decimal
    take_profit_bps: Decimal
    stop_loss_bps: Decimal


@dataclass(frozen=True)
class PriorityPrice:
    desired_price: Decimal
    price: Decimal
    ticks_improved: int
    passive: bool
    reason: str


@dataclass(frozen=True)
class AegisFlowCandidate:
    symbol: str
    expected_utility_bps: Decimal
    confidence: Decimal
    model: AegisFlowModelOutput
    reasons: tuple[str, ...]

    @property
    def eligible(self) -> bool:
        return not self.reasons


@dataclass(frozen=True)
class AegisFlowDecision:
    symbol: str
    expected_utility_bps: Decimal
    entry_price: Decimal | None
    take_profit_price: Decimal | None
    adaptive_stop_price: Decimal | None
    hard_stop_price: Decimal | None
    confidence: Decimal
    action_reason: str


def _clamp(value: Decimal, lower: Decimal, upper: Decimal) -> Decimal:
    return max(lower, min(upper, value))


def _round_to_tick(value: Decimal, tick: Decimal, rounding: str) -> Decimal:
    if tick <= 0:
        return Decimal("0")
    return (value / tick).to_integral_value(rounding=rounding) * tick


class AegisFlowStrategy:
    """Research-only adaptive order-book barrier strategy.

    AegisFlow consumes competing-risk model outputs, emits SignalProposal only,
    and exposes its latest barrier plan for deterministic paper replay.
    """

    strategy_id = "aegis_flow_adaptive_barrier_research_v1"

    def __init__(self, config: AegisFlowConfig, symbol: str, model: Any | None = None) -> None:
        self.config = config
        self.symbol = symbol
        self.model = model
        self.last_decision: AegisFlowDecision | None = None
        self._entry_price: Decimal | None = None
        self._adaptive_stop_price: Decimal | None = None
        self._hard_stop_price: Decimal | None = None
        self._take_profit_price: Decimal | None = None

    @staticmethod
    def _decimal(value: object, default: Decimal = Decimal("0")) -> Decimal:
        try:
            if value is None or pd.isna(value):
                return default
            return Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError):
            return default

    @staticmethod
    def _timestamp(row: pd.Series) -> datetime | None:
        try:
            return datetime.fromisoformat(str(row["timestamp"])).astimezone(UTC)
        except (KeyError, TypeError, ValueError):
            return None

    def _model_output(self, row: pd.Series) -> AegisFlowModelOutput:
        values = {
            column: self._decimal(row.get(column), Decimal("-1"))
            for column in AEGIS_FLOW_MODEL_COLUMNS
        }
        if (
            any(values[column] < 0 for column in AEGIS_FLOW_MODEL_COLUMNS)
            and self.model is not None
        ):
            prediction = self.model.predict_frame(pd.DataFrame([row.to_dict()]))
            predicted = prediction.iloc[0] if isinstance(prediction, pd.DataFrame) else prediction
            if isinstance(predicted, pd.Series):
                predicted = predicted.to_dict()
            if isinstance(predicted, dict):
                for column in AEGIS_FLOW_MODEL_COLUMNS:
                    values[column] = self._decimal(
                        predicted.get(column, values[column]), values[column]
                    )

        requested_tp = self._decimal(
            row.get("_aegis_take_profit_bps"), values["_aegis_mfe_q50_bps"]
        )
        requested_sl = self._decimal(row.get("_aegis_stop_loss_bps"), values["_aegis_mae_q95_bps"])
        if requested_tp <= 0:
            requested_tp = self.config.default_take_profit_bps
        if requested_sl <= 0:
            requested_sl = self.config.default_stop_loss_bps
        return AegisFlowModelOutput(
            entry_fill_probability=values["_aegis_p_entry_fill"],
            take_profit_first_probability=values["_aegis_p_take_profit_first"],
            stop_first_probability=values["_aegis_p_stop_first"],
            timeout_probability=values["_aegis_p_timeout"],
            expected_timeout_bps=values["_aegis_expected_timeout_bps"],
            mfe_q50_bps=values["_aegis_mfe_q50_bps"],
            mae_q95_bps=values["_aegis_mae_q95_bps"],
            uncertainty=values["_aegis_uncertainty"],
            take_profit_bps=_clamp(
                requested_tp,
                max(
                    self.config.minimum_take_profit_bps,
                    self.config.estimated_round_trip_cost_bps + self.config.minimum_net_edge_bps,
                ),
                self.config.maximum_take_profit_bps,
            ),
            stop_loss_bps=_clamp(
                requested_sl,
                self.config.minimum_stop_loss_bps,
                min(self.config.maximum_stop_loss_bps, self.config.hard_stop_bps),
            ),
        )

    def _model_reasons(self, row: pd.Series, output: AegisFlowModelOutput) -> list[str]:
        reasons: list[str] = []
        probabilities = (
            output.entry_fill_probability,
            output.take_profit_first_probability,
            output.stop_first_probability,
            output.timeout_probability,
            output.uncertainty,
        )
        if bool(row.get("_aegis_model_ready", False)) is not True:
            reasons.append("model_not_ready")
        if any(value < 0 or value > 1 for value in probabilities):
            reasons.append("invalid_model_probability")
        outcome_sum = (
            output.take_profit_first_probability
            + output.stop_first_probability
            + output.timeout_probability
        )
        if abs(outcome_sum - Decimal("1")) > self.config.probability_sum_tolerance:
            reasons.append("outcome_probabilities_do_not_sum_to_one")
        if output.entry_fill_probability < self.config.minimum_entry_fill_probability:
            reasons.append("entry_fill_probability_below_threshold")
        if output.take_profit_first_probability < self.config.minimum_take_profit_probability:
            reasons.append("take_profit_probability_below_threshold")
        if output.uncertainty > self.config.maximum_uncertainty:
            reasons.append("model_uncertainty_above_threshold")
        return reasons

    def _book_reasons(self, row: pd.Series) -> list[str]:
        reasons: list[str] = []
        bid = self._decimal(row.get("bid_price"))
        ask = self._decimal(row.get("ask_price"))
        tick = self._decimal(row.get("tick_size"))
        if bool(row.get("stale_flag", False)):
            reasons.append("stale_data")
        if bool(row.get("gap_flag", False)):
            reasons.append("sequence_gap_or_missing_data")
        if bid <= 0 or ask <= bid:
            reasons.append("invalid_top_of_book")
        if tick <= 0:
            reasons.append("invalid_tick_size")
        spread = self._decimal(row.get("relative_spread_bps"), Decimal("9999"))
        if spread > self.config.maximum_relative_spread_bps:
            reasons.append("spread_above_threshold")
        imbalance = abs(self._decimal(row.get("depth_imbalance")))
        if imbalance > self.config.maximum_depth_imbalance_abs:
            reasons.append("depth_imbalance_above_threshold")
        return reasons

    def expected_utility_bps(self, output: AegisFlowModelOutput) -> Decimal:
        tp_net = output.take_profit_bps - self.config.estimated_round_trip_cost_bps
        sl_net = -output.stop_loss_bps - self.config.estimated_round_trip_cost_bps
        timeout_net = output.expected_timeout_bps - self.config.estimated_round_trip_cost_bps
        conditional = (
            output.take_profit_first_probability * tp_net
            + output.stop_first_probability * sl_net
            + output.timeout_probability * timeout_net
        )
        uncertainty_penalty = output.uncertainty * self.config.hard_stop_bps
        return output.entry_fill_probability * conditional - uncertainty_penalty

    def evaluate_candidate(self, row: pd.Series) -> AegisFlowCandidate:
        output = self._model_output(row)
        reasons = self._book_reasons(row) + self._model_reasons(row, output)
        utility = self.expected_utility_bps(output)
        if utility < self.config.minimum_expected_utility_bps:
            reasons.append("expected_utility_below_threshold")
        confidence = _clamp(
            output.entry_fill_probability
            * output.take_profit_first_probability
            * (Decimal("1") - max(Decimal("0"), output.uncertainty)),
            Decimal("0"),
            Decimal("1"),
        )
        return AegisFlowCandidate(
            symbol=str(row.get("symbol", self.symbol)),
            expected_utility_bps=utility,
            confidence=confidence,
            model=output,
            reasons=tuple(dict.fromkeys(reasons)),
        )

    def rank_pairs(self, frame: pd.DataFrame) -> list[AegisFlowCandidate]:
        candidates = [
            self.evaluate_candidate(row)
            for _, row in frame.head(self.config.universe_size).iterrows()
        ]
        return sorted(
            candidates, key=lambda item: (item.eligible, item.expected_utility_bps), reverse=True
        )

    def select_pair(self, frame: pd.DataFrame) -> AegisFlowCandidate | None:
        ranked = self.rank_pairs(frame)
        return ranked[0] if ranked and ranked[0].eligible else None

    def priority_buy_price(self, row: pd.Series, desired_price: Decimal) -> PriorityPrice:
        bid = self._decimal(row.get("bid_price"))
        ask = self._decimal(row.get("ask_price"))
        tick = self._decimal(row.get("tick_size"))
        if desired_price <= 0 or bid <= 0 or ask <= bid or tick <= 0:
            return PriorityPrice(desired_price, Decimal("0"), 0, False, "invalid_book_or_tick")
        passive_cap = ask - tick
        concession_cap = desired_price * (
            Decimal("1") + self.config.maximum_priority_concession_bps / Decimal("10000")
        )
        improved = desired_price + tick * self.config.priority_ticks
        if bid + tick <= passive_cap:
            improved = max(improved, bid + tick)
        price = _round_to_tick(min(improved, passive_cap, concession_cap), tick, ROUND_FLOOR)
        if price < desired_price or price >= ask:
            return PriorityPrice(
                desired_price, Decimal("0"), 0, False, "no_valid_passive_improvement"
            )
        ticks = int((price - _round_to_tick(desired_price, tick, ROUND_FLOOR)) / tick)
        return PriorityPrice(desired_price, price, max(0, ticks), True, "valid_post_only_price")

    def priority_sell_price(
        self,
        row: pd.Series,
        desired_price: Decimal,
        minimum_profitable_price: Decimal,
    ) -> PriorityPrice:
        bid = self._decimal(row.get("bid_price"))
        ask = self._decimal(row.get("ask_price"))
        tick = self._decimal(row.get("tick_size"))
        if desired_price <= 0 or bid <= 0 or ask <= bid or tick <= 0:
            return PriorityPrice(desired_price, Decimal("0"), 0, False, "invalid_book_or_tick")
        passive_floor = bid + tick
        improved = desired_price - tick * self.config.priority_ticks
        if ask - tick >= passive_floor:
            improved = min(improved, ask - tick)
        price = _round_to_tick(
            max(improved, passive_floor, minimum_profitable_price), tick, ROUND_CEILING
        )
        if price > desired_price or price <= bid:
            return PriorityPrice(
                desired_price, Decimal("0"), 0, False, "no_valid_passive_improvement"
            )
        ticks = int((_round_to_tick(desired_price, tick, ROUND_CEILING) - price) / tick)
        return PriorityPrice(desired_price, price, max(0, ticks), True, "valid_post_only_price")

    def _feature_hash(self, row: pd.Series, output: AegisFlowModelOutput) -> str:
        payload = {
            "symbol": str(row.get("symbol", self.symbol)),
            "bid": str(self._decimal(row.get("bid_price"))),
            "ask": str(self._decimal(row.get("ask_price"))),
            "tick": str(self._decimal(row.get("tick_size"))),
            "model": {key: str(value) for key, value in output.__dict__.items()},
        }
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _abstain(
        self,
        ts: datetime,
        feature_hash: str,
        reasons: tuple[str, ...],
    ) -> SignalProposal:
        return SignalProposal(
            self.symbol,
            SignalSide.HOLD,
            ts,
            Decimal("0"),
            Decimal("0"),
            "AegisFlow NO_TRADE",
            self.strategy_id,
            abstain=True,
            abstention_reasons=reasons,
            features_hash=feature_hash,
        )

    def _entry_signal(
        self,
        row: pd.Series,
        ts: datetime,
        candidate: AegisFlowCandidate,
        feature_hash: str,
    ) -> SignalProposal:
        reference = self._decimal(row.get("microprice"))
        if reference <= 0:
            bid = self._decimal(row.get("bid_price"))
            ask = self._decimal(row.get("ask_price"))
            reference = (bid + ask) / Decimal("2")
        desired = reference * (Decimal("1") - self.config.entry_offset_bps / Decimal("10000"))
        priority = self.priority_buy_price(row, desired)
        if not priority.passive:
            return self._abstain(ts, feature_hash, (priority.reason,))
        self.last_decision = AegisFlowDecision(
            self.symbol,
            candidate.expected_utility_bps,
            priority.price,
            None,
            None,
            None,
            candidate.confidence,
            "adaptive_entry",
        )
        return SignalProposal(
            self.symbol,
            SignalSide.BUY,
            ts,
            candidate.expected_utility_bps,
            candidate.confidence,
            (
                f"AegisFlow paper entry desired={desired} priority_price={priority.price} "
                f"ticks_improved={priority.ticks_improved} "
                f"utility_bps={candidate.expected_utility_bps}"
            ),
            self.strategy_id,
            features_hash=feature_hash,
            metadata={
                "requested_limit_price": str(priority.price),
                "order_style": "post_only",
                "priority_ticks": priority.ticks_improved,
                "expected_utility_bps": str(candidate.expected_utility_bps),
            },
        )

    def _position_signal(
        self,
        row: pd.Series,
        ts: datetime,
        candidate: AegisFlowCandidate,
        feature_hash: str,
    ) -> SignalProposal:
        fill_price = self._decimal(row.get("_aegis_entry_price", row.get("position_entry_price")))
        if self._entry_price is None:
            if fill_price <= 0:
                return self._abstain(ts, feature_hash, ("missing_executed_entry_price",))
            self._entry_price = fill_price
        output = candidate.model
        hard_stop = self._entry_price * (
            Decimal("1") - self.config.hard_stop_bps / Decimal("10000")
        )
        model_stop = self._entry_price * (Decimal("1") - output.stop_loss_bps / Decimal("10000"))
        self._hard_stop_price = hard_stop
        self._adaptive_stop_price = max(
            hard_stop,
            model_stop,
            self._adaptive_stop_price or Decimal("0"),
        )
        desired_target = self._entry_price * (
            Decimal("1") + output.take_profit_bps / Decimal("10000")
        )
        minimum_profitable = self._entry_price * (
            Decimal("1")
            + (self.config.estimated_round_trip_cost_bps + self.config.minimum_net_edge_bps)
            / Decimal("10000")
        )
        priority_target = self.priority_sell_price(row, desired_target, minimum_profitable)
        self._take_profit_price = (
            priority_target.price if priority_target.passive else desired_target
        )
        bid = self._decimal(row.get("bid_price"))

        exit_reason: str | None = None
        risk_reducing = False
        if bid <= self._hard_stop_price:
            exit_reason = "hard_stop"
            risk_reducing = True
        elif bid <= self._adaptive_stop_price:
            exit_reason = "adaptive_stop"
            risk_reducing = True
        elif output.stop_first_probability >= self.config.emergency_stop_probability:
            exit_reason = "model_risk_exit"
            risk_reducing = True
        elif candidate.expected_utility_bps < Decimal("0"):
            exit_reason = "negative_continuation_utility"
            risk_reducing = True
        elif bid >= self._take_profit_price:
            exit_reason = "dynamic_take_profit"

        self.last_decision = AegisFlowDecision(
            self.symbol,
            candidate.expected_utility_bps,
            self._entry_price,
            self._take_profit_price,
            self._adaptive_stop_price,
            self._hard_stop_price,
            candidate.confidence,
            exit_reason or "hold_dynamic_barriers",
        )
        if exit_reason is not None:
            gross_bps = (bid / self._entry_price - Decimal("1")) * Decimal("10000")
            return SignalProposal(
                self.symbol,
                SignalSide.SELL,
                ts,
                gross_bps,
                candidate.confidence,
                (
                    f"AegisFlow paper exit reason={exit_reason} bid={bid} "
                    f"stop={self._adaptive_stop_price} target={self._take_profit_price}"
                ),
                self.strategy_id,
                features_hash=feature_hash,
                metadata={
                    "risk_reducing": risk_reducing,
                    "exit_reason": exit_reason,
                    "adaptive_stop_price": str(self._adaptive_stop_price),
                    "take_profit_price": str(self._take_profit_price),
                },
            )
        return SignalProposal(
            self.symbol,
            SignalSide.HOLD,
            ts,
            candidate.expected_utility_bps,
            candidate.confidence,
            (
                f"AegisFlow hold stop={self._adaptive_stop_price} "
                f"target={self._take_profit_price} utility_bps={candidate.expected_utility_bps}"
            ),
            self.strategy_id,
            features_hash=feature_hash,
            metadata={
                "adaptive_stop_price": str(self._adaptive_stop_price),
                "hard_stop_price": str(self._hard_stop_price),
                "take_profit_price": str(self._take_profit_price),
            },
        )

    def propose(self, row: pd.Series, has_position: bool) -> SignalProposal:
        ts = self._timestamp(row)
        if ts is None:
            ts = datetime.now(UTC)
            return self._abstain(ts, "", ("missing_or_invalid_timestamp",))
        output = self._model_output(row)
        feature_hash = self._feature_hash(row, output)
        candidate = self.evaluate_candidate(row)
        if not has_position:
            self._entry_price = None
            self._adaptive_stop_price = None
            self._hard_stop_price = None
            self._take_profit_price = None
            if not candidate.eligible:
                return self._abstain(ts, feature_hash, candidate.reasons)
            return self._entry_signal(row, ts, candidate, feature_hash)
        # A held position must remain exit-capable even if entry thresholds are no
        # longer met; only malformed book/model state causes a fail-closed HOLD.
        blocking = tuple(
            reason
            for reason in candidate.reasons
            if reason
            in {
                "stale_data",
                "sequence_gap_or_missing_data",
                "invalid_top_of_book",
                "invalid_tick_size",
                "model_not_ready",
                "invalid_model_probability",
                "outcome_probabilities_do_not_sum_to_one",
            }
        )
        if blocking:
            return self._abstain(ts, feature_hash, blocking)
        return self._position_signal(row, ts, candidate, feature_hash)

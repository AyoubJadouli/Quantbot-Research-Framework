from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import sha256

import pandas as pd

from quantbot.domain.signals import SignalProposal, SignalSide


@dataclass(frozen=True)
class ChronosEdgeStrategyConfig:
    minimum_probability: Decimal = Decimal("0.70")
    minimum_take_profit_bps: Decimal = Decimal("40")
    minimum_expected_net_bps: Decimal = Decimal("19")
    minimum_horizon_minutes: int = 15
    maximum_horizon_minutes: int = 240


class ChronosEdgeStrategy:
    """Fail-closed adapter for a trained ChronosEdge research artifact."""

    strategy_id = "chronos_edge_40_research_v1"

    def __init__(self, config: ChronosEdgeStrategyConfig, symbol: str) -> None:
        self.config = config
        self.symbol = symbol
        self._entry_signal_time: datetime | None = None
        self._horizon_minutes: int | None = None
        self._take_profit_bps: Decimal | None = None
        self._stop_loss_bps: Decimal | None = None

    @staticmethod
    def _decimal(value: object, default: Decimal = Decimal("0")) -> Decimal:
        try:
            if value is None or pd.isna(value):
                return default
            return Decimal(str(value))
        except (InvalidOperation, ValueError):
            return default

    @staticmethod
    def _timestamp(row: pd.Series) -> datetime:
        value = pd.Timestamp(row.get("timestamp", datetime.now(UTC)))
        if value.tzinfo is None:
            value = value.tz_localize("UTC")
        return value.tz_convert("UTC").to_pydatetime()

    def _feature_hash(self, row: pd.Series) -> str:
        payload = {
            key: str(row.get(key))
            for key in sorted(row.index)
            if not str(key).startswith("position_")
        }
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _hold(
        self,
        timestamp: datetime,
        feature_hash: str,
        reasons: tuple[str, ...],
    ) -> SignalProposal:
        return SignalProposal(
            self.symbol,
            SignalSide.HOLD,
            timestamp,
            Decimal("0"),
            Decimal("0"),
            "abstain",
            self.strategy_id,
            abstain=True,
            abstention_reasons=reasons,
            features_hash=feature_hash,
        )

    def _reset(self) -> None:
        self._entry_signal_time = None
        self._horizon_minutes = None
        self._take_profit_bps = None
        self._stop_loss_bps = None

    def _entry(self, row: pd.Series, timestamp: datetime, feature_hash: str) -> SignalProposal:
        reasons: list[str] = []
        probability = self._decimal(row.get("_chronos_viability_probability"), Decimal("-1"))
        take_profit = self._decimal(row.get("_chronos_tp_bps"), Decimal("0"))
        stop_loss = self._decimal(row.get("_chronos_sl_bps"), Decimal("0"))
        expected_net = self._decimal(row.get("_chronos_expected_net_bps"), Decimal("-9999"))
        horizon = int(self._decimal(row.get("_chronos_horizon_minutes"), Decimal("0")))
        if bool(row.get("_chronos_model_ready", False)) is not True:
            reasons.append("model_not_ready")
        if bool(row.get("stale_flag", False)):
            reasons.append("stale_data")
        if bool(row.get("gap_flag", False)):
            reasons.append("missing_or_gapped_data")
        if probability < self.config.minimum_probability:
            reasons.append("viability_probability_below_threshold")
        if take_profit < self.config.minimum_take_profit_bps:
            reasons.append("take_profit_below_40bps")
        if stop_loss <= 0:
            reasons.append("invalid_stop_loss")
        if expected_net < self.config.minimum_expected_net_bps:
            reasons.append("expected_net_below_19bps")
        if (
            not self.config.minimum_horizon_minutes
            <= horizon
            <= self.config.maximum_horizon_minutes
        ):
            reasons.append("invalid_dynamic_horizon")
        if reasons:
            return self._hold(timestamp, feature_hash, tuple(reasons))

        self._entry_signal_time = timestamp
        self._horizon_minutes = horizon
        self._take_profit_bps = take_profit
        self._stop_loss_bps = stop_loss
        return SignalProposal(
            self.symbol,
            SignalSide.BUY,
            timestamp,
            take_profit,
            min(Decimal("0.999"), probability),
            (
                f"paper entry: horizon_minutes={horizon} tp_bps={take_profit} "
                f"sl_bps={stop_loss} expected_net_bps={expected_net}"
            ),
            self.strategy_id,
            features_hash=feature_hash,
            metadata={
                "dynamic_horizon_minutes": horizon,
                "dynamic_take_profit_bps": str(take_profit),
                "dynamic_stop_loss_bps": str(stop_loss),
                "predicted_future_max_bps": str(self._decimal(row.get("_chronos_future_max_bps"))),
            },
        )

    def _position(self, row: pd.Series, timestamp: datetime, feature_hash: str) -> SignalProposal:
        entry_price = self._decimal(
            row.get("position_entry_price", row.get("_chronos_entry_price")), Decimal("0")
        )
        if (
            entry_price <= 0
            or self._entry_signal_time is None
            or self._horizon_minutes is None
            or self._take_profit_bps is None
            or self._stop_loss_bps is None
        ):
            return self._hold(timestamp, feature_hash, ("missing_position_contract",))

        target = entry_price * (Decimal("1") + self._take_profit_bps / Decimal("10000"))
        stop = entry_price * (Decimal("1") - self._stop_loss_bps / Decimal("10000"))
        low = self._decimal(row.get("low", row.get("bid_price")), Decimal("0"))
        high = self._decimal(row.get("high", row.get("bid_price")), Decimal("0"))
        close = self._decimal(row.get("close", row.get("bid_price")), Decimal("0"))
        reason: str | None = None
        strength = Decimal("0")
        if low > 0 and low <= stop:
            reason = f"protective exit: dynamic_stop={stop}"
            strength = -self._stop_loss_bps
        elif high > 0 and high >= target:
            reason = f"target exit: dynamic_take_profit={target}"
            strength = self._take_profit_bps
        elif timestamp - self._entry_signal_time >= timedelta(minutes=self._horizon_minutes):
            reason = f"time exit: dynamic_horizon_minutes={self._horizon_minutes} close={close}"

        if reason is not None:
            self._reset()
            return SignalProposal(
                self.symbol,
                SignalSide.SELL,
                timestamp,
                strength,
                Decimal("1"),
                reason,
                self.strategy_id,
                features_hash=feature_hash,
            )
        return SignalProposal(
            self.symbol,
            SignalSide.HOLD,
            timestamp,
            Decimal("0"),
            Decimal("1"),
            "hold: dynamic interval remains active",
            self.strategy_id,
            features_hash=feature_hash,
        )

    def propose(self, row: pd.Series, has_position: bool) -> SignalProposal:
        timestamp = self._timestamp(row)
        feature_hash = self._feature_hash(row)
        if not has_position:
            self._reset()
            return self._entry(row, timestamp, feature_hash)
        return self._position(row, timestamp, feature_hash)

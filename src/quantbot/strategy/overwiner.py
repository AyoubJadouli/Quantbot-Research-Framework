from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from typing import cast

import numpy as np
import pandas as pd

from quantbot.domain.signals import SignalProposal, SignalSide

OVERWINER_ROUNDTRIP_FEE_BPS = Decimal("21")
OVERWINER_MODEL_COLUMNS = (
    "_overwiner_model_ready",
    "_overwiner_schema_match",
    "_overwiner_selected_symbol",
    "_overwiner_entry_probability",
    "_overwiner_expected_net_bps",
    "_overwiner_uncertainty",
    "_overwiner_exit_now",
)


@dataclass(frozen=True)
class OverWinerStrategyConfig:
    minimum_entry_probability: Decimal = Decimal("0.70")
    minimum_expected_net_bps: Decimal = Decimal("1")
    maximum_uncertainty: Decimal = Decimal("0.20")

    def __post_init__(self) -> None:
        if not Decimal("0") <= self.minimum_entry_probability <= Decimal("1"):
            raise ValueError("minimum_entry_probability must be between zero and one")
        if self.minimum_expected_net_bps <= Decimal("0"):
            raise ValueError("minimum_expected_net_bps must be positive")
        if not Decimal("0") <= self.maximum_uncertainty <= Decimal("1"):
            raise ValueError("maximum_uncertainty must be between zero and one")


class OverWinerStrategy:
    """Fail-closed adapter for OverWiner research-model outputs.

    The adapter emits :class:`SignalProposal` values only. Expected net edge is
    supplied by the model after the fixed 21 bps total round-trip fee contract;
    this class neither constructs orders nor calls a broker.
    """

    strategy_id = "overwiner_cross_pair_research_v1"

    def __init__(self, config: OverWinerStrategyConfig, symbol: str) -> None:
        self.config = config
        self.symbol = symbol.upper()

    @staticmethod
    def _strict_bool(value: object) -> bool | None:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        return None

    @staticmethod
    def _decimal(value: object) -> Decimal | None:
        try:
            if value is None or pd.isna(value):
                return None
            converted = Decimal(str(value))
        except (InvalidOperation, TypeError, ValueError):
            return None
        return converted if converted.is_finite() else None

    @staticmethod
    def _timestamp(row: pd.Series) -> datetime | None:
        value = row.get("timestamp")
        if value is None:
            return None
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            return None
        if pd.isna(timestamp):
            return None
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        return cast(datetime, timestamp.tz_convert("UTC").to_pydatetime())

    def _feature_hash(self, row: pd.Series) -> str:
        audited_columns = (
            "timestamp",
            "symbol",
            "stale_flag",
            "gap_flag",
            *OVERWINER_MODEL_COLUMNS,
        )
        payload = {column: str(row.get(column)) for column in audited_columns}
        payload["minimum_entry_probability"] = str(self.config.minimum_entry_probability)
        payload["minimum_expected_net_bps"] = str(self.config.minimum_expected_net_bps)
        payload["maximum_uncertainty"] = str(self.config.maximum_uncertainty)
        payload["roundtrip_fee_bps"] = str(OVERWINER_ROUNDTRIP_FEE_BPS)
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _health_reasons(self, row: pd.Series) -> tuple[str, ...]:
        reasons: list[str] = []
        ready = self._strict_bool(row.get("_overwiner_model_ready"))
        schema_match = self._strict_bool(row.get("_overwiner_schema_match"))
        stale = self._strict_bool(row.get("stale_flag"))
        gap = self._strict_bool(row.get("gap_flag"))

        if ready is None:
            reasons.append("model_ready_state_unknown")
        elif not ready:
            reasons.append("model_not_ready")
        if schema_match is None:
            reasons.append("model_schema_state_unknown")
        elif not schema_match:
            reasons.append("model_schema_mismatch")
        if stale is None:
            reasons.append("stale_state_unknown")
        elif stale:
            reasons.append("stale_data")
        if gap is None:
            reasons.append("gap_state_unknown")
        elif gap:
            reasons.append("missing_or_gapped_data")
        return tuple(reasons)

    def _metadata(
        self,
        row: pd.Series,
        *,
        risk_review_reasons: tuple[str, ...] = (),
    ) -> dict[str, object]:
        selected = str(row.get("_overwiner_selected_symbol", "")).upper()
        return {
            "paper_only": True,
            "selected_symbol": selected,
            "roundtrip_fee_bps": str(OVERWINER_ROUNDTRIP_FEE_BPS),
            "expected_net_is_after_roundtrip_fee": True,
            "risk_review_required": bool(risk_review_reasons),
            "risk_review_reasons": list(risk_review_reasons),
        }

    def _hold(
        self,
        row: pd.Series,
        timestamp: datetime,
        feature_hash: str,
        reasons: tuple[str, ...],
        *,
        risk_review_reasons: tuple[str, ...] = (),
        abstain: bool = True,
    ) -> SignalProposal:
        return SignalProposal(
            self.symbol,
            SignalSide.HOLD,
            timestamp,
            Decimal("0"),
            Decimal("0"),
            "abstain" if abstain else "hold: model continuation remains active",
            self.strategy_id,
            abstain=abstain,
            abstention_reasons=reasons if abstain else (),
            features_hash=feature_hash,
            metadata=self._metadata(row, risk_review_reasons=risk_review_reasons),
        )

    def _entry_signal(
        self,
        row: pd.Series,
        timestamp: datetime,
        feature_hash: str,
    ) -> SignalProposal:
        reasons = list(self._health_reasons(row))
        review_reasons = list(reasons)
        selected = str(row.get("_overwiner_selected_symbol", "")).strip().upper()
        row_symbol = str(row.get("symbol", self.symbol)).strip().upper()
        probability = self._decimal(row.get("_overwiner_entry_probability"))
        expected_net = self._decimal(row.get("_overwiner_expected_net_bps"))
        uncertainty = self._decimal(row.get("_overwiner_uncertainty"))

        if not selected:
            reasons.append("selected_symbol_missing")
            review_reasons.append("selected_symbol_missing")
        elif selected == "NO_TRADE":
            reasons.append("model_selected_no_trade")
        elif selected != self.symbol:
            reasons.append("selected_symbol_mismatch")
        if row_symbol != self.symbol:
            reasons.append("row_symbol_mismatch")
            review_reasons.append("row_symbol_mismatch")

        if probability is None or not Decimal("0") <= probability <= Decimal("1"):
            reasons.append("invalid_entry_probability")
            review_reasons.append("invalid_entry_probability")
        elif probability < self.config.minimum_entry_probability:
            reasons.append("entry_probability_below_threshold")

        if expected_net is None:
            reasons.append("invalid_expected_net_bps")
            review_reasons.append("invalid_expected_net_bps")
        elif expected_net < self.config.minimum_expected_net_bps:
            reasons.append("expected_net_below_threshold")

        if uncertainty is None or not Decimal("0") <= uncertainty <= Decimal("1"):
            reasons.append("invalid_uncertainty")
            review_reasons.append("invalid_uncertainty")
        elif uncertainty > self.config.maximum_uncertainty:
            reasons.append("uncertainty_above_threshold")

        if reasons:
            return self._hold(
                row,
                timestamp,
                feature_hash,
                tuple(dict.fromkeys(reasons)),
                risk_review_reasons=tuple(dict.fromkeys(review_reasons)),
            )

        if probability is None or expected_net is None or uncertainty is None:
            invalid_reasons = ("invalid_model_output",)
            return self._hold(
                row,
                timestamp,
                feature_hash,
                invalid_reasons,
                risk_review_reasons=invalid_reasons,
            )
        metadata = self._metadata(row)
        metadata.update(
            {
                "entry_probability": str(probability),
                "expected_net_bps": str(expected_net),
                "uncertainty": str(uncertainty),
            }
        )
        return SignalProposal(
            self.symbol,
            SignalSide.BUY,
            timestamp,
            expected_net,
            probability,
            (
                f"OverWiner paper entry selected={selected} probability={probability} "
                f"expected_net_bps={expected_net} after_roundtrip_fee_bps=21"
            ),
            self.strategy_id,
            features_hash=feature_hash,
            metadata=metadata,
        )

    def _position_signal(
        self,
        row: pd.Series,
        timestamp: datetime,
        feature_hash: str,
    ) -> SignalProposal:
        health_reasons = self._health_reasons(row)
        if health_reasons:
            return self._hold(
                row,
                timestamp,
                feature_hash,
                health_reasons,
                risk_review_reasons=health_reasons,
            )

        exit_now = self._strict_bool(row.get("_overwiner_exit_now"))
        if exit_now is None:
            reasons = ("exit_model_state_unknown",)
            return self._hold(
                row,
                timestamp,
                feature_hash,
                reasons,
                risk_review_reasons=reasons,
            )
        if not exit_now:
            return self._hold(
                row,
                timestamp,
                feature_hash,
                (),
                abstain=False,
            )

        expected_net = self._decimal(row.get("_overwiner_expected_net_bps")) or Decimal("0")
        metadata = self._metadata(row)
        metadata.update(
            {
                "risk_reducing": True,
                "exit_reason": "model_exit_now",
                "expected_net_bps": str(expected_net),
            }
        )
        return SignalProposal(
            self.symbol,
            SignalSide.SELL,
            timestamp,
            expected_net,
            Decimal("1"),
            "OverWiner paper exit: explicit model_exit_now",
            self.strategy_id,
            features_hash=feature_hash,
            metadata=metadata,
        )

    def propose(self, row: pd.Series, has_position: bool) -> SignalProposal:
        timestamp = self._timestamp(row)
        feature_hash = self._feature_hash(row)
        if timestamp is None:
            timestamp = datetime.now(UTC)
            reasons = ("missing_or_invalid_timestamp",)
            return self._hold(
                row,
                timestamp,
                feature_hash,
                reasons,
                risk_review_reasons=reasons,
            )
        if has_position:
            return self._position_signal(row, timestamp, feature_hash)
        return self._entry_signal(row, timestamp, feature_hash)

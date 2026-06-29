from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from quantbot.config.schema import CostConfig
from quantbot.domain.money import ZERO
from quantbot.domain.orders import OrderIntent, OrderType


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    maker_fee_bps: Decimal
    taker_fee_bps: Decimal
    fee_floor_bps: Decimal
    spread_bps: Decimal
    slippage_bps: Decimal
    latency_bps: Decimal
    missed_fill_bps: Decimal
    queue_uncertainty_bps: Decimal
    adverse_selection_bps: Decimal
    cancellation_delay_bps: Decimal
    rejection_bps: Decimal
    rounding_bps: Decimal
    safety_margin_bps: Decimal

    @property
    def total_bps(self) -> Decimal:
        fee_side = max(self.maker_fee_bps if self.maker_fee_bps else ZERO, self.fee_floor_bps)
        # Use two-sided fee floor even for maker-first because exit may not be maker.
        fees = fee_side * Decimal("2")
        return fees + self.spread_bps + self.slippage_bps + self.latency_bps + self.missed_fill_bps + self.queue_uncertainty_bps + self.adverse_selection_bps + self.cancellation_delay_bps + self.rejection_bps + self.rounding_bps + self.safety_margin_bps

    def as_dict(self) -> dict[str, str]:
        return {k: str(getattr(self, k)) for k in self.__dataclass_fields__}


class ConservativeCostModel:
    def __init__(self, config: CostConfig) -> None:
        self.config = config

    def estimate(self, intent: OrderIntent | None, spread_bps: Decimal) -> CostBreakdown:
        maker = max(self.config.maker_fee_bps, self.config.fee_floor_bps)
        taker = max(self.config.taker_fee_bps, self.config.fee_floor_bps)
        queue = self.config.queue_uncertainty_bps
        missed = self.config.missed_fill_bps
        if intent is not None and intent.order_type == OrderType.MARKETABLE_LIMIT:
            queue = Decimal("0")
            missed = Decimal("0")
        return CostBreakdown(
            maker_fee_bps=maker,
            taker_fee_bps=taker,
            fee_floor_bps=self.config.fee_floor_bps,
            spread_bps=spread_bps,
            slippage_bps=self.config.slippage_bps,
            latency_bps=self.config.latency_bps,
            missed_fill_bps=missed,
            queue_uncertainty_bps=queue,
            adverse_selection_bps=self.config.adverse_selection_bps,
            cancellation_delay_bps=self.config.cancellation_delay_bps,
            rejection_bps=self.config.rejection_bps,
            rounding_bps=Decimal("1"),
            safety_margin_bps=self.config.safety_margin_bps,
        )

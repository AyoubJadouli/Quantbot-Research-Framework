from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json

import pandas as pd

from quantbot.config.schema import StrategyConfig
from quantbot.domain.signals import SignalProposal, SignalSide


class VolatilityBreakoutBaseline:
    strategy_id = "vol_breakout_abstention_v1"

    def __init__(self, config: StrategyConfig, symbol: str) -> None:
        self.config = config
        self.symbol = symbol

    def _hash_features(self, row: pd.Series) -> str:
        keys = ["momentum_bps", "realized_vol_bps", "relative_spread_bps", "dollar_volume", "liquidity_regime", "volatility_regime"]
        payload = {k: float(row.get(k, 0.0)) for k in keys}
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def propose(self, row: pd.Series, has_position: bool) -> SignalProposal:
        ts = datetime.fromisoformat(str(row["timestamp"])).astimezone(timezone.utc) if "timestamp" in row else datetime.now(timezone.utc)
        momentum = Decimal(str(row.get("momentum_bps", 0)))
        vol = Decimal(str(row.get("realized_vol_bps", 0)))
        spread = Decimal(str(row.get("relative_spread_bps", 9999)))
        dollar_volume = Decimal(str(row.get("dollar_volume", 0)))
        reasons: list[str] = []
        if bool(row.get("stale_flag", False)):
            reasons.append("stale_data")
        if bool(row.get("gap_flag", False)):
            reasons.append("sequence_gap_or_missing_data")
        if spread > self.config.max_relative_spread_bps:
            reasons.append("spread_above_threshold")
        if dollar_volume < self.config.min_dollar_volume:
            reasons.append("insufficient_dollar_volume")
        if vol > self.config.max_volatility_bps:
            reasons.append("volatility_too_high")
        if vol < self.config.min_volatility_bps:
            reasons.append("volatility_too_low")
        if has_position and momentum <= self.config.exit_momentum_bps:
            return SignalProposal(self.symbol, SignalSide.SELL, ts, abs(momentum), Decimal("0.55"), "exit: momentum faded", self.strategy_id, features_hash=self._hash_features(row))
        if not has_position and momentum >= self.config.momentum_threshold_bps and not reasons:
            confidence = min(Decimal("0.85"), Decimal("0.50") + momentum / Decimal("1000"))
            return SignalProposal(self.symbol, SignalSide.BUY, ts, momentum, confidence, "breakout with acceptable spread/liquidity/volatility", self.strategy_id, features_hash=self._hash_features(row))
        if not has_position and momentum < self.config.momentum_threshold_bps:
            reasons.append("momentum_below_threshold")
        return SignalProposal(self.symbol, SignalSide.HOLD, ts, momentum, Decimal("0"), "abstain", self.strategy_id, abstain=True, abstention_reasons=tuple(reasons), features_hash=self._hash_features(row))

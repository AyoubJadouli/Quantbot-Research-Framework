from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json

import pandas as pd

from quantbot.domain.signals import SignalProposal, SignalSide


@dataclass(frozen=True)
class DynamicTrendConfig:
    lookback_bars: int = 360
    fast_ema_bars: int = 120
    slow_ema_bars: int = 720
    entry_momentum_bps: Decimal = Decimal("40")
    exit_momentum_bps: Decimal = Decimal("-20")
    min_trend_bps: Decimal = Decimal("5")
    trailing_atr_multiple: Decimal = Decimal("4")
    min_trailing_stop_bps: Decimal = Decimal("80")
    max_trailing_stop_bps: Decimal = Decimal("450")
    max_relative_spread_bps: Decimal = Decimal("120")
    min_dollar_volume: Decimal = Decimal("1")
    max_volatility_bps: Decimal = Decimal("1500")
    min_volatility_bps: Decimal = Decimal("0")


class DynamicTrendFollowingStrategy:
    strategy_id = "dynamic_trend_following_v1"

    def __init__(self, config: DynamicTrendConfig, symbol: str) -> None:
        self.config = config
        self.symbol = symbol
        self._history: deque[Decimal] = deque(maxlen=max(config.lookback_bars, config.slow_ema_bars) + 2)
        self._fast_ema: Decimal | None = None
        self._slow_ema: Decimal | None = None
        self._peak: Decimal | None = None

    def _hash_features(self, payload: dict[str, object]) -> str:
        return sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def _update_ema(self, close: Decimal) -> None:
        if self._fast_ema is None:
            self._fast_ema = close
        else:
            alpha_fast = Decimal("2") / Decimal(self.config.fast_ema_bars + 1)
            self._fast_ema = alpha_fast * close + (Decimal("1") - alpha_fast) * self._fast_ema
        if self._slow_ema is None:
            self._slow_ema = close
        else:
            alpha_slow = Decimal("2") / Decimal(self.config.slow_ema_bars + 1)
            self._slow_ema = alpha_slow * close + (Decimal("1") - alpha_slow) * self._slow_ema

    def propose(self, row: pd.Series, has_position: bool) -> SignalProposal:
        ts = (
            datetime.fromisoformat(str(row["timestamp"])).astimezone(timezone.utc)
            if "timestamp" in row
            else datetime.now(timezone.utc)
        )
        close = Decimal(str(row.get("close", 0)))
        if close <= 0:
            return SignalProposal(
                self.symbol,
                SignalSide.HOLD,
                ts,
                Decimal("0"),
                Decimal("0"),
                "abstain",
                self.strategy_id,
                abstain=True,
                abstention_reasons=("invalid_close",),
            )
        self._history.append(close)
        self._update_ema(close)
        if not has_position:
            self._peak = None
        else:
            self._peak = close if self._peak is None else max(self._peak, close)

        spread = Decimal(str(row.get("relative_spread_bps", 9999)))
        vol = Decimal(str(row.get("realized_vol_bps", 0)))
        atr = Decimal(str(row.get("atr_bps", 0)))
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

        trend_bps = Decimal("0")
        if self._fast_ema is not None and self._slow_ema is not None:
            trend_bps = (self._fast_ema - self._slow_ema) / close * Decimal("10000")
        momentum = Decimal("0")
        if len(self._history) > self.config.lookback_bars:
            previous = self._history[-self.config.lookback_bars - 1]
            momentum = (close / previous - Decimal("1")) * Decimal("10000")
        trailing_stop_bps = min(
            self.config.max_trailing_stop_bps,
            max(self.config.min_trailing_stop_bps, self.config.trailing_atr_multiple * atr),
        )
        drawdown_from_peak_bps = Decimal("0")
        if self._peak and self._peak > 0:
            drawdown_from_peak_bps = (close / self._peak - Decimal("1")) * Decimal("10000")

        payload = {
            "momentum_bps": momentum,
            "trend_bps": trend_bps,
            "realized_vol_bps": vol,
            "atr_bps": atr,
            "trailing_stop_bps": trailing_stop_bps,
            "drawdown_from_peak_bps": drawdown_from_peak_bps,
            "spread_bps": spread,
            "dollar_volume": dollar_volume,
        }
        feature_hash = self._hash_features(payload)

        if has_position:
            if drawdown_from_peak_bps <= -trailing_stop_bps:
                return SignalProposal(
                    self.symbol,
                    SignalSide.SELL,
                    ts,
                    abs(drawdown_from_peak_bps),
                    Decimal("0.60"),
                    "exit: dynamic trailing stop",
                    self.strategy_id,
                    features_hash=feature_hash,
                )
            if momentum <= self.config.exit_momentum_bps or trend_bps < -self.config.min_trend_bps:
                return SignalProposal(
                    self.symbol,
                    SignalSide.SELL,
                    ts,
                    max(abs(momentum), abs(trend_bps)),
                    Decimal("0.55"),
                    "exit: trend faded",
                    self.strategy_id,
                    features_hash=feature_hash,
                )

        warm = len(self._history) > self.config.lookback_bars and self._slow_ema is not None
        if (
            not has_position
            and warm
            and momentum >= self.config.entry_momentum_bps
            and trend_bps >= self.config.min_trend_bps
            and not reasons
        ):
            confidence = min(Decimal("0.85"), Decimal("0.50") + momentum / Decimal("2000"))
            return SignalProposal(
                self.symbol,
                SignalSide.BUY,
                ts,
                momentum,
                confidence,
                "time-series momentum with positive EMA trend",
                self.strategy_id,
                features_hash=feature_hash,
            )

        if not warm:
            reasons.append("trend_warmup")
        if momentum < self.config.entry_momentum_bps:
            reasons.append("momentum_below_entry")
        if trend_bps < self.config.min_trend_bps:
            reasons.append("trend_below_entry")
        return SignalProposal(
            self.symbol,
            SignalSide.HOLD,
            ts,
            momentum,
            Decimal("0"),
            "abstain",
            self.strategy_id,
            abstain=True,
            abstention_reasons=tuple(reasons),
            features_hash=feature_hash,
        )

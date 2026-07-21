"""Spot-safe inverse-weakness wrapper around the frozen Plan-0053 engine.

Only the causal cross-pair ranking is inverted.  Actual rolling returns remain
negative in persisted attempts, while entry, exit, fee, capital-slot, calendar,
bootstrap, and gate mechanics are delegated unchanged to Plan 0053.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from quantbot.research.low_anchor_momentum import (
    FROZEN_PROFILES,
    PAIR_COUNT,
    PROFILE_NAMES,
    CausalSignalInputs,
    LowAnchorConfig,
    LowAnchorProfile,
    MarketBars,
    ProfileResult,
    prepare_causal_inputs,
    run_profile,
)

ACTUAL_RETURN_THRESHOLD_BPS: Final[float] = -50.0
INVERSE_RANKING_THRESHOLD_BPS: Final[float] = 50.0
SELECTOR_NAME: Final[str] = "minimum_actual_120m_return_lowest_pair_tie"
RANKING_TRANSFORM: Final[str] = "negate_actual_120m_return"

FloatArray = NDArray[np.float64]


def _readonly_float(values: np.ndarray, *, name: str) -> FloatArray:
    raw = np.asarray(values)
    if raw.dtype.kind != "f":
        raise TypeError(f"{name} must use a floating-point dtype")
    result = np.array(raw, dtype=np.float64, copy=True)
    if not bool(np.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite values")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class InverseWeaknessConfig:
    actual_return_threshold_bps: float = ACTUAL_RETURN_THRESHOLD_BPS
    inverse_ranking_threshold_bps: float = INVERSE_RANKING_THRESHOLD_BPS
    selector: str = SELECTOR_NAME
    ranking_transform: str = RANKING_TRANSFORM
    long_only: bool = True
    fully_funded_spot_only: bool = True
    borrowing_allowed: bool = False
    short_selling_allowed: bool = False
    derivatives_allowed: bool = False
    trade_authorized: bool = False
    operational_action: str = "NO_TRADE"

    def __post_init__(self) -> None:
        expected = (
            ACTUAL_RETURN_THRESHOLD_BPS,
            INVERSE_RANKING_THRESHOLD_BPS,
            SELECTOR_NAME,
            RANKING_TRANSFORM,
            True,
            True,
            False,
            False,
            False,
            False,
            "NO_TRADE",
        )
        actual = (
            self.actual_return_threshold_bps,
            self.inverse_ranking_threshold_bps,
            self.selector,
            self.ranking_transform,
            self.long_only,
            self.fully_funded_spot_only,
            self.borrowing_allowed,
            self.short_selling_allowed,
            self.derivatives_allowed,
            self.trade_authorized,
            self.operational_action,
        )
        if actual != expected:
            raise ValueError("inverse weakness configuration is frozen and spot-safe")


@dataclass(frozen=True)
class InverseCausalInputs:
    """Actual causal returns plus their exact negated ranking representation."""

    actual_trailing_2h_return_bps: FloatArray
    inverse_ranking_bps: FloatArray
    trailing_1h_low: FloatArray

    def __post_init__(self) -> None:
        actual = _readonly_float(
            self.actual_trailing_2h_return_bps,
            name="actual_trailing_2h_return_bps",
        )
        ranking = _readonly_float(
            self.inverse_ranking_bps,
            name="inverse_ranking_bps",
        )
        lows = _readonly_float(self.trailing_1h_low, name="trailing_1h_low")
        if (
            actual.ndim != 2
            or actual.shape[1] != PAIR_COUNT
            or ranking.shape != actual.shape
            or lows.shape != actual.shape
        ):
            raise ValueError("inverse causal inputs must share shape [time, 10]")
        if not np.array_equal(ranking, -actual):
            raise ValueError("inverse ranking must be the exact negation of actual returns")
        if bool(np.any(lows <= 0.0)):
            raise ValueError("trailing one-hour lows must be strictly positive")
        object.__setattr__(self, "actual_trailing_2h_return_bps", actual)
        object.__setattr__(self, "inverse_ranking_bps", ranking)
        object.__setattr__(self, "trailing_1h_low", lows)


def prepare_inverse_causal_inputs(market: MarketBars) -> InverseCausalInputs:
    actual = prepare_causal_inputs(market)
    return InverseCausalInputs(
        actual_trailing_2h_return_bps=actual.trailing_2h_return_bps,
        inverse_ranking_bps=-actual.trailing_2h_return_bps,
        trailing_1h_low=actual.trailing_1h_low,
    )


def _restore_actual_attempt_returns(
    result: ProfileResult,
    inverse: InverseCausalInputs,
    config: InverseWeaknessConfig,
) -> ProfileResult:
    corrected = []
    for attempt in result.attempts:
        actual_return = float(
            inverse.actual_trailing_2h_return_bps[
                attempt.signal_index,
                attempt.pair_index,
            ]
        )
        ranking_score = float(
            inverse.inverse_ranking_bps[
                attempt.signal_index,
                attempt.pair_index,
            ]
        )
        row = inverse.actual_trailing_2h_return_bps[attempt.signal_index]
        expected_pair = int(np.argmin(row))
        if actual_return >= config.actual_return_threshold_bps:
            raise RuntimeError("inverse attempt does not satisfy strict actual return < -50 bps")
        if expected_pair != attempt.pair_index:
            raise RuntimeError("inverse attempt did not select the minimum actual return")
        if not np.isclose(
            attempt.trailing_2h_return_bps,
            ranking_score,
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError("base-engine inverse ranking score changed unexpectedly")
        corrected.append(
            replace(
                attempt,
                trailing_2h_return_bps=actual_return,
            )
        )
    return replace(result, attempts=tuple(corrected))


def run_inverse_profile(
    market: MarketBars,
    profile: LowAnchorProfile | str,
    *,
    inverse_inputs: InverseCausalInputs | None = None,
    base_config: LowAnchorConfig | None = None,
    inverse_config: InverseWeaknessConfig | None = None,
) -> ProfileResult:
    active_inverse = inverse_config or InverseWeaknessConfig()
    active_base = base_config or LowAnchorConfig()
    prepared = inverse_inputs or prepare_inverse_causal_inputs(market)
    expected_shape = (len(market.timestamps_ns), PAIR_COUNT)
    if prepared.actual_trailing_2h_return_bps.shape != expected_shape:
        raise ValueError("inverse causal inputs do not align to market rows")
    ranking_inputs = CausalSignalInputs(
        trailing_2h_return_bps=prepared.inverse_ranking_bps,
        trailing_1h_low=prepared.trailing_1h_low,
    )
    base_result = run_profile(
        market,
        profile,
        causal_inputs=ranking_inputs,
        config=active_base,
    )
    corrected = _restore_actual_attempt_returns(
        base_result,
        prepared,
        active_inverse,
    )
    if corrected.trade_authorized or corrected.operational_action != "NO_TRADE":
        raise RuntimeError("inverse weakness wrapper cannot authorize trading")
    return corrected


def run_all_inverse_profiles(
    market: MarketBars,
    *,
    base_config: LowAnchorConfig | None = None,
    inverse_config: InverseWeaknessConfig | None = None,
) -> tuple[ProfileResult, ...]:
    active_base = base_config or LowAnchorConfig()
    active_inverse = inverse_config or InverseWeaknessConfig()
    prepared = prepare_inverse_causal_inputs(market)
    return tuple(
        run_inverse_profile(
            market,
            profile,
            inverse_inputs=prepared,
            base_config=active_base,
            inverse_config=active_inverse,
        )
        for profile in FROZEN_PROFILES
    )


def terminal_status(results: Sequence[ProfileResult]) -> str:
    normalized = tuple(results)
    if tuple(result.profile.name for result in normalized) != PROFILE_NAMES:
        raise ValueError("inverse terminal status requires all five frozen profiles in order")
    if any(
        result.trade_authorized or result.operational_action != "NO_TRADE" for result in normalized
    ):
        raise ValueError("inverse weakness research can never authorize trading")
    if any(result.gate.passed for result in normalized):
        return "EXPLORATORY_INVERSE_WEAKNESS_SIGNAL_REQUIRES_PROSPECTIVE_CONFIRMATION"
    return "NO_SUPPORTED_INVERSE_WEAKNESS_PROFILE"


__all__ = [
    "ACTUAL_RETURN_THRESHOLD_BPS",
    "INVERSE_RANKING_THRESHOLD_BPS",
    "InverseCausalInputs",
    "InverseWeaknessConfig",
    "RANKING_TRANSFORM",
    "SELECTOR_NAME",
    "prepare_inverse_causal_inputs",
    "run_all_inverse_profiles",
    "run_inverse_profile",
    "terminal_status",
]

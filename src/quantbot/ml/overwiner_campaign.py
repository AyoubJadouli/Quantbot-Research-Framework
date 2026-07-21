from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_model import EXIT_HORIZONS_MINUTES, QUANTILE_LEVELS
from quantbot.ml.overwiner_validation import (
    BacktestResult,
    FrozenPolicy,
    PredictionFrame,
    ValidationSelection,
)


@dataclass(frozen=True)
class IndexRange:
    start: int
    stop: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop <= self.start:
            raise ValueError("index range must be non-empty and increasing")

    @property
    def rows(self) -> int:
        return self.stop - self.start

    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class OverWinerCampaignSplits:
    inner_train: IndexRange
    inner_validation: IndexRange
    final_train: IndexRange
    policy_validation: IndexRange
    locked_test: IndexRange
    prediction: IndexRange
    purge_minutes: int


def _timestamp_ns(value: str) -> int:
    parsed = np.datetime64(value, "ns")
    if bool(np.isnat(parsed)):
        raise ValueError(f"invalid timestamp boundary: {value}")
    return int(parsed.astype(np.int64))


def _index_at(timestamps: np.ndarray, value_ns: int) -> int:
    index = int(np.searchsorted(timestamps, value_ns, side="left"))
    if index >= len(timestamps) or int(timestamps[index]) != value_ns:
        raise ValueError("campaign boundary is absent from the one-minute dataset")
    return index


def make_campaign_splits(
    timestamps: np.ndarray,
    label_mask: np.ndarray,
    *,
    inner_validation_start: str = "2025-12-01T00:00:00",
    policy_validation_start: str = "2026-01-01T00:00:00",
    test_start: str = "2026-02-01T00:00:00",
    test_end: str = "2026-07-01T00:00:00",
    purge_minutes: int = 60,
) -> OverWinerCampaignSplits:
    """Create the immutable architecture, policy, and locked-test chronology."""

    values = np.asarray(timestamps)
    mask = np.asarray(label_mask)
    if values.ndim != 1 or values.dtype != np.dtype("int64"):
        raise ValueError("timestamps must be one-dimensional int64 nanoseconds")
    if mask.shape != (len(values), PAIR_COUNT) or mask.dtype != np.dtype("bool"):
        raise ValueError("label_mask must be bool with shape [time, 10]")
    if len(values) < 2 or bool(np.any(np.diff(values) != ONE_MINUTE_NS)):
        raise ValueError("campaign requires a contiguous one-minute dataset")
    if purge_minutes < max(EXIT_HORIZONS_MINUTES):
        raise ValueError("purge must cover the longest terminal-return horizon")

    inner_ns = _timestamp_ns(inner_validation_start)
    policy_ns = _timestamp_ns(policy_validation_start)
    test_ns = _timestamp_ns(test_start)
    end_ns = _timestamp_ns(test_end)
    if not inner_ns < policy_ns < test_ns < end_ns:
        raise ValueError("campaign boundaries must be strictly chronological")
    purge_ns = purge_minutes * ONE_MINUTE_NS

    inner_start = _index_at(values, inner_ns)
    policy_start = _index_at(values, policy_ns)
    test_start_index = _index_at(values, test_ns)
    # The dataset may end exactly at test_end, so searchsorted is intentional here.
    test_end_index = int(np.searchsorted(values, end_ns, side="left"))
    if test_end_index <= test_start_index:
        raise ValueError("locked test is absent from the dataset")

    inner_train_stop = int(np.searchsorted(values, inner_ns - purge_ns, side="left"))
    inner_validation_stop = int(
        np.searchsorted(values, policy_ns - purge_ns, side="left")
    )
    final_train_stop = inner_validation_stop
    policy_validation_stop = int(
        np.searchsorted(values, test_ns - purge_ns, side="left")
    )

    fully_labeled: np.ndarray = np.asarray(mask.all(axis=1), dtype=np.bool_)
    invalid_test = np.flatnonzero(~fully_labeled[test_start_index:test_end_index])
    if len(invalid_test):
        test_end_index = test_start_index + int(invalid_test[0])

    splits = OverWinerCampaignSplits(
        inner_train=IndexRange(0, inner_train_stop),
        inner_validation=IndexRange(inner_start, inner_validation_stop),
        final_train=IndexRange(0, final_train_stop),
        policy_validation=IndexRange(policy_start, policy_validation_stop),
        locked_test=IndexRange(test_start_index, test_end_index),
        prediction=IndexRange(policy_start, test_end_index),
        purge_minutes=purge_minutes,
    )
    supervised = (
        splits.inner_train,
        splits.inner_validation,
        splits.final_train,
        splits.policy_validation,
        splits.locked_test,
    )
    if any(not bool(fully_labeled[item.start : item.stop].all()) for item in supervised):
        raise ValueError("a supervised campaign interval contains incomplete labels")
    return splits


def average_prediction_sets(
    prediction_sets: Sequence[Mapping[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    if not prediction_sets:
        raise ValueError("at least one prediction set is required")
    required = {
        "mean_net_bps",
        "net_quantiles_bps",
        "p_positive",
        "p_net_ge_30",
    }
    reference = prediction_sets[0]
    if set(reference) != required:
        raise ValueError("prediction set keys do not match the model contract")
    result: dict[str, np.ndarray] = {}
    for name in sorted(required):
        arrays = [np.asarray(values[name], dtype=np.float64) for values in prediction_sets]
        if any(array.shape != arrays[0].shape for array in arrays):
            raise ValueError("ensemble prediction shapes do not match")
        averaged = np.mean(np.stack(arrays, axis=0), axis=0)
        result[name] = averaged.astype(np.float32)
    if bool(np.any(result["p_net_ge_30"] > result["p_positive"] + 1e-6)):
        raise ValueError("ensemble probabilities are incoherent")
    if bool(np.any(np.diff(result["net_quantiles_bps"], axis=-1) < -1e-5)):
        raise ValueError("ensemble quantiles are not monotone")
    return result


def prediction_frame_from_outputs(
    *,
    timestamps: np.ndarray,
    symbols: Sequence[str],
    availability: np.ndarray,
    outputs: Mapping[str, np.ndarray],
    split: str,
    model_id: str,
) -> PredictionFrame:
    quantiles = np.asarray(outputs["net_quantiles_bps"])
    q10_index = QUANTILE_LEVELS.index(0.10)
    frame = PredictionFrame(
        timestamps=np.asarray(timestamps, dtype=np.int64),
        symbols=tuple(symbols),
        horizons_minutes=EXIT_HORIZONS_MINUTES,
        mean_net_bps=np.asarray(outputs["mean_net_bps"], dtype=np.float32),
        q10_net_bps=np.asarray(quantiles[..., q10_index], dtype=np.float32),
        p_positive=np.asarray(outputs["p_positive"], dtype=np.float32),
        p_net_ge_30=np.asarray(outputs["p_net_ge_30"], dtype=np.float32),
        data_valid=np.asarray(availability, dtype=bool),
        split=split,  # type: ignore[arg-type]
        model_id=model_id,
    )
    frame.validate()
    return frame


def fee_stress_metrics(
    result: BacktestResult, extra_round_trip_bps: float
) -> dict[str, float | int]:
    if extra_round_trip_bps < 0.0 or not np.isfinite(extra_round_trip_bps):
        raise ValueError("extra fee stress must be finite and non-negative")
    net = np.asarray(
        [trade.realized_net_bps - extra_round_trip_bps for trade in result.trades],
        dtype=np.float64,
    )
    if len(net) == 0:
        return {
            "extra_round_trip_bps": float(extra_round_trip_bps),
            "trades": 0,
            "sum_net_bps": 0.0,
            "compounded_return_bps": 0.0,
            "total_log_return": 0.0,
            "win_rate": 0.0,
            "maximum_drawdown_bps": 0.0,
        }
    factors = 1.0 + net / 10_000.0
    if bool(np.any(factors <= 0.0)):
        raise ValueError("fee stress creates a non-positive equity factor")
    log_equity = np.cumsum(np.log(factors))
    peaks = np.maximum.accumulate(np.concatenate((np.zeros(1), log_equity)))[1:]
    total_log = float(log_equity[-1])
    compounded = (
        float("inf")
        if total_log > np.log(np.finfo(np.float64).max) - 2.0
        else float(np.expm1(total_log) * 10_000.0)
    )
    return {
        "extra_round_trip_bps": float(extra_round_trip_bps),
        "trades": len(net),
        "sum_net_bps": float(net.sum()),
        "compounded_return_bps": compounded,
        "total_log_return": total_log,
        "win_rate": float(np.mean(net > 0.0)),
        "maximum_drawdown_bps": float(np.max(-np.expm1(log_equity - peaks)) * 10_000.0),
    }


def freeze_stress_robust_policy(
    selection: ValidationSelection,
    *,
    extra_round_trip_bps: float = 5.0,
) -> FrozenPolicy:
    """Freeze the best validation candidate that stays positive under fee stress."""

    accepted = [evaluation for evaluation in selection.evaluations if evaluation.accepted]
    base = selection.policy
    if not accepted:
        return FrozenPolicy(
            enabled=False,
            candidate=None,
            selected_on_model_id=base.selected_on_model_id,
            validation_start_ns=base.validation_start_ns,
            validation_end_ns=base.validation_end_ns,
            candidate_count=len(selection.evaluations),
            reason="NO_TRADE: no validation candidate passed all constraints",
        )

    eligible: list[tuple[float, float, int, Any]] = []
    for index, evaluation in enumerate(selection.evaluations):
        if not evaluation.accepted:
            continue
        stress = fee_stress_metrics(evaluation.result, extra_round_trip_bps)
        stressed_log = float(stress["total_log_return"])
        if stressed_log <= 0.0:
            continue
        eligible.append(
            (
                stressed_log,
                -evaluation.result.maximum_drawdown_bps,
                -index,
                evaluation,
            )
        )
    if not eligible:
        return FrozenPolicy(
            enabled=False,
            candidate=None,
            selected_on_model_id=base.selected_on_model_id,
            validation_start_ns=base.validation_start_ns,
            validation_end_ns=base.validation_end_ns,
            candidate_count=len(selection.evaluations),
            reason=(
                "NO_TRADE: no validation candidate remained positive under "
                f"+{extra_round_trip_bps:g} bps fee stress"
            ),
        )
    evaluation = max(eligible, key=lambda item: item[:3])[3]
    return FrozenPolicy(
        enabled=True,
        candidate=evaluation.candidate,
        selected_on_model_id=base.selected_on_model_id,
        validation_start_ns=base.validation_start_ns,
        validation_end_ns=base.validation_end_ns,
        candidate_count=len(selection.evaluations),
        reason=(
            "frozen from validation only after remaining positive under "
            f"+{extra_round_trip_bps:g} bps fee stress"
        ),
    )


def backtest_result_payload(result: BacktestResult) -> dict[str, object]:
    net = np.asarray([trade.realized_net_bps for trade in result.trades], dtype=np.float64)
    return {
        "status": result.status,
        "reason": result.reason,
        "trades": len(result.trades),
        "wins": int(np.sum(net > 0.0)),
        "win_rate": result.win_rate,
        "average_net_bps": float(np.mean(net)) if len(net) else None,
        "median_net_bps": float(np.median(net)) if len(net) else None,
        "sum_net_bps": result.sum_net_bps,
        "compounded_return_bps": result.total_return_bps,
        "total_log_return": result.total_log_return,
        "maximum_drawdown_bps": result.maximum_drawdown_bps,
        "exposure_fraction": result.exposure_fraction,
        "positive_calibration": asdict(result.positive_calibration),
        "net_ge_30_calibration": asdict(result.net_ge_30_calibration),
        "monthly": [asdict(row) for row in result.monthly],
        "by_symbol": [asdict(row) for row in result.by_symbol],
        "maximum_month_trade_share": result.maximum_month_trade_share,
        "maximum_symbol_trade_share": result.maximum_symbol_trade_share,
        "considered_rows": result.considered_rows,
        "invalid_or_abstained_rows": result.invalid_or_abstained_rows,
    }


__all__ = [
    "IndexRange",
    "OverWinerCampaignSplits",
    "average_prediction_sets",
    "backtest_result_payload",
    "fee_stress_metrics",
    "freeze_stress_robust_policy",
    "make_campaign_splits",
    "prediction_frame_from_outputs",
]

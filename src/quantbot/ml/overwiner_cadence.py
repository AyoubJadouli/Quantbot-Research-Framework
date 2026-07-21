from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_set_target_store import (
    UNIQUE_ACTION_COUNT,
    OverWinerSetTargetStore,
)

BASE_ROUND_TRIP_COST_BPS = 21.0
FIXED_OPPORTUNITY_HURDLE = 0.5
MINUTES_PER_UTC_DAY = 1_440


@dataclass(frozen=True)
class TimingPredictionFrame:
    timestamps: np.ndarray
    p_opportunity: np.ndarray
    top3_action_ids: np.ndarray
    top3_conditional_probability: np.ndarray
    map_action_id: np.ndarray
    source_path: str
    source_sha256: str

    def __post_init__(self) -> None:
        timestamps = np.asarray(self.timestamps)
        opportunity = np.asarray(self.p_opportunity)
        action_ids = np.asarray(self.top3_action_ids)
        conditional = np.asarray(self.top3_conditional_probability)
        map_action = np.asarray(self.map_action_id)
        rows = len(timestamps)
        if timestamps.shape != (rows,) or timestamps.dtype != np.dtype("int64"):
            raise ValueError("prediction timestamps must be one-dimensional int64")
        if rows < 1 or (rows > 1 and np.any(np.diff(timestamps) != ONE_MINUTE_NS)):
            raise ValueError("prediction timestamps must be non-empty contiguous one-minute rows")
        if opportunity.shape != (rows, PAIR_COUNT):
            raise ValueError("p_opportunity must have shape [time, 10]")
        if opportunity.dtype != np.dtype("float32"):
            raise ValueError("p_opportunity must use float32")
        if not bool(np.isfinite(opportunity).all()) or bool(
            np.any((opportunity < 0.0) | (opportunity > 1.0))
        ):
            raise ValueError("p_opportunity must be finite and in [0, 1]")
        expected_top_shape = (rows, PAIR_COUNT, 3)
        if action_ids.shape != expected_top_shape or action_ids.dtype != np.dtype("uint8"):
            raise ValueError("top3_action_ids must have uint8 shape [time, 10, 3]")
        if bool(np.any((action_ids < 1) | (action_ids > UNIQUE_ACTION_COUNT))):
            raise ValueError("top action IDs must use the frozen 1..140 vocabulary")
        if bool(np.any(np.diff(np.sort(action_ids, axis=-1), axis=-1) == 0)):
            raise ValueError("top action IDs must be unique within each pair row")
        if conditional.shape != expected_top_shape or conditional.dtype != np.dtype(
            "float32"
        ):
            raise ValueError(
                "top3_conditional_probability must have float32 shape [time, 10, 3]"
            )
        if not bool(np.isfinite(conditional).all()) or bool(
            np.any((conditional < 0.0) | (conditional > 1.0))
        ):
            raise ValueError("top conditional probabilities must be finite and in [0, 1]")
        if bool(np.any(np.diff(conditional.astype(np.float64), axis=-1) > 1e-8)):
            raise ValueError("top conditional probabilities must be ordered descending")
        if bool(np.any(conditional.sum(axis=-1) > 1.0 + 1e-6)):
            raise ValueError("saved top-three conditional mass cannot exceed one")
        if map_action.shape != (rows, PAIR_COUNT) or map_action.dtype != np.dtype("uint8"):
            raise ValueError("map_action_id must have uint8 shape [time, 10]")
        expected_map = np.where(
            opportunity > FIXED_OPPORTUNITY_HURDLE,
            action_ids[..., 0],
            0,
        ).astype(np.uint8)
        if not np.array_equal(map_action, expected_map):
            raise ValueError("map_action_id does not match the frozen 0.5 hurdle contract")
        if len(self.source_sha256) != 64:
            raise ValueError("prediction source hash must be a SHA-256 digest")

    @property
    def top_action_ids(self) -> np.ndarray:
        return np.asarray(self.top3_action_ids)[..., 0]

    @property
    def top_conditional_probability(self) -> np.ndarray:
        return np.asarray(self.top3_conditional_probability)[..., 0]

    @property
    def joint_top_action_score(self) -> np.ndarray:
        return np.asarray(self.p_opportunity, dtype=np.float64) * np.asarray(
            self.top_conditional_probability, dtype=np.float64
        )


@dataclass(frozen=True)
class TimingAction:
    action_id: int
    entry_delay_minutes: int
    actual_exit_offset_minutes: int

    def __post_init__(self) -> None:
        if not 1 <= self.action_id <= UNIQUE_ACTION_COUNT:
            raise ValueError("action_id must be in 1..140")
        if self.entry_delay_minutes < 0:
            raise ValueError("entry delay cannot be negative")
        if self.actual_exit_offset_minutes <= self.entry_delay_minutes:
            raise ValueError("exit offset must be after the delayed entry")

    @property
    def holding_minutes(self) -> int:
        return self.actual_exit_offset_minutes - self.entry_delay_minutes


@dataclass(frozen=True)
class TimingActionVocabulary:
    actions: tuple[TimingAction, ...]
    maximum_lookahead_minutes: int

    def __post_init__(self) -> None:
        if len(self.actions) != UNIQUE_ACTION_COUNT:
            raise ValueError("cadence replay requires exactly 140 timing actions")
        expected_ids = tuple(range(1, UNIQUE_ACTION_COUNT + 1))
        if tuple(action.action_id for action in self.actions) != expected_ids:
            raise ValueError("timing actions must be ordered by contiguous ID 1..140")
        maximum = max(action.actual_exit_offset_minutes for action in self.actions)
        if self.maximum_lookahead_minutes != maximum or maximum != 68:
            raise ValueError("timing vocabulary must preserve the frozen 68-minute lookahead")

    def action(self, action_id: int) -> TimingAction:
        if not 1 <= action_id <= len(self.actions):
            raise IndexError("action ID is outside the timing vocabulary")
        return self.actions[action_id - 1]


@dataclass(frozen=True)
class CadenceCountData:
    predictions: TimingPredictionFrame
    store_row_indices: np.ndarray
    target_valid: np.ndarray
    vocabulary: TimingActionVocabulary
    calendar_days: int

    def __post_init__(self) -> None:
        rows = len(self.predictions.timestamps)
        indices = np.asarray(self.store_row_indices)
        valid = np.asarray(self.target_valid)
        if indices.shape != (rows,) or indices.dtype != np.dtype("int64"):
            raise ValueError("store_row_indices must be int64 and align to predictions")
        if len(indices) > 1 and np.any(np.diff(indices) != 1):
            raise ValueError("prediction-to-store row indices must be contiguous")
        if valid.shape != (rows, PAIR_COUNT) or valid.dtype != np.dtype("bool"):
            raise ValueError("target_valid must have bool shape [time, 10]")
        if self.calendar_days < 1:
            raise ValueError("calendar_days must be positive")


@dataclass(frozen=True)
class CadenceReplayData:
    count_data: CadenceCountData
    open_prices: np.ndarray
    close_prices: np.ndarray
    symbols: tuple[str, ...]

    def __post_init__(self) -> None:
        opens = np.asarray(self.open_prices)
        closes = np.asarray(self.close_prices)
        if opens.ndim != 2 or opens.shape[1] != PAIR_COUNT or closes.shape != opens.shape:
            raise ValueError("aligned prices must have shape [store_time, 10]")
        if opens.dtype != np.dtype("float32") or closes.dtype != np.dtype("float32"):
            raise ValueError("aligned cadence prices must use float32")
        if len(self.symbols) != PAIR_COUNT or len(set(self.symbols)) != PAIR_COUNT:
            raise ValueError("cadence replay requires ten unique symbols")
        final_store_row = int(self.count_data.store_row_indices[-1])
        if (
            final_store_row + self.count_data.vocabulary.maximum_lookahead_minutes
            >= len(opens)
        ):
            raise ValueError("prediction window lacks complete execution-price lookahead")


@dataclass(frozen=True)
class PreparedCadenceSignals:
    count_data: CadenceCountData
    has_eligible_pair: np.ndarray
    best_pair: np.ndarray
    best_action_id: np.ndarray
    best_score: np.ndarray
    best_p_opportunity: np.ndarray
    best_conditional_probability: np.ndarray
    exit_offset_minutes: np.ndarray
    execution_valid: np.ndarray

    def __post_init__(self) -> None:
        rows = len(self.count_data.predictions.timestamps)
        one_dimensional = (
            self.has_eligible_pair,
            self.best_pair,
            self.best_action_id,
            self.best_score,
            self.best_p_opportunity,
            self.best_conditional_probability,
            self.exit_offset_minutes,
            self.execution_valid,
        )
        if any(np.asarray(values).shape != (rows,) for values in one_dimensional):
            raise ValueError("prepared cadence signal arrays must align to prediction rows")


@dataclass(frozen=True)
class CadenceCountResult:
    threshold: float
    trades: int
    trades_per_utc_day: float
    invalid_execution_abstentions: int


@dataclass(frozen=True)
class CadenceCalibration:
    target_trades_per_utc_day: float
    threshold: float
    december_trades: int
    achieved_trades_per_utc_day: float
    absolute_cadence_error: float
    candidate_threshold_count: int
    search_mode: str


@dataclass(frozen=True)
class CadenceTrade:
    signal_index: int
    store_signal_index: int
    signal_time_ns: int
    entry_time_ns: int
    exit_time_ns: int
    pair_index: int
    symbol: str
    action_id: int
    entry_delay_minutes: int
    actual_exit_offset_minutes: int
    holding_minutes: int
    reservation_minutes: int
    score: float
    p_opportunity: float
    conditional_action_probability: float
    realized_net_bps: float
    base_round_trip_cost_bps_already_included: float = BASE_ROUND_TRIP_COST_BPS


@dataclass(frozen=True)
class DistributionSummary:
    minimum: float | None
    q10: float | None
    q25: float | None
    median: float | None
    mean: float | None
    q75: float | None
    q90: float | None
    maximum: float | None


@dataclass(frozen=True)
class StressPerformance:
    extra_round_trip_bps: float
    trades: int
    wins: int
    win_rate: float | None
    sum_net_bps: float
    compounded_return_bps: float
    maximum_drawdown_bps: float


@dataclass(frozen=True)
class SymbolCadencePerformance:
    symbol: str
    trades: int
    trade_share: float
    wins: int
    sum_net_bps: float


@dataclass(frozen=True)
class CadenceReplayResult:
    threshold: float
    target_trades_per_utc_day: float | None
    calendar_days: int
    trades: tuple[CadenceTrade, ...]
    trade_count: int
    trades_per_utc_day: float
    active_utc_days: int
    active_day_fraction: float
    wins: int
    win_rate: float | None
    sum_net_bps: float
    compounded_return_bps: float
    mean_trade_net_bps: float | None
    median_trade_net_bps: float | None
    maximum_drawdown_bps: float
    occupied_exposure_fraction: float
    holding_minutes: DistributionSummary
    reservation_minutes: DistributionSummary
    by_symbol: tuple[SymbolCadencePerformance, ...]
    maximum_symbol_trade_share: float
    invalid_execution_abstentions: int
    stresses: tuple[StressPerformance, ...]
    absolute_cadence_error: float | None


@dataclass(frozen=True)
class CadenceGateDecision:
    passed: bool
    reasons: tuple[str, ...]
    minimum_trades: int
    maximum_drawdown_bps: float
    maximum_symbol_trade_share: float
    required_extra_stress_bps: float


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_timing_prediction_frame(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> TimingPredictionFrame:
    source = Path(path)
    observed_hash = sha256_file(source)
    if expected_sha256 is not None and observed_hash != expected_sha256:
        raise ValueError("frozen timing-prediction SHA-256 mismatch")
    with np.load(source, allow_pickle=False) as artifact:
        expected = {
            "timestamps",
            "p_opportunity",
            "top3_action_ids",
            "top3_conditional_probability",
            "map_action_id",
        }
        if set(artifact.files) != expected:
            raise ValueError("timing-prediction artifact keys do not match the frozen contract")
        return TimingPredictionFrame(
            timestamps=np.array(artifact["timestamps"], dtype=np.int64, copy=True),
            p_opportunity=np.array(
                artifact["p_opportunity"], dtype=np.float32, copy=True
            ),
            top3_action_ids=np.array(
                artifact["top3_action_ids"], dtype=np.uint8, copy=True
            ),
            top3_conditional_probability=np.array(
                artifact["top3_conditional_probability"], dtype=np.float32, copy=True
            ),
            map_action_id=np.array(
                artifact["map_action_id"], dtype=np.uint8, copy=True
            ),
            source_path=str(source),
            source_sha256=observed_hash,
        )


def action_vocabulary_from_manifest(
    manifest: Mapping[str, object],
) -> TimingActionVocabulary:
    raw_vocabulary = manifest.get("vocabulary")
    raw_surface = manifest.get("surface_schema")
    if not isinstance(raw_vocabulary, Mapping) or not isinstance(raw_surface, Mapping):
        raise ValueError("set-target manifest lacks vocabulary/surface schema")
    raw_actions = raw_vocabulary.get("actions")
    if not isinstance(raw_actions, Sequence) or isinstance(raw_actions, (str, bytes)):
        raise ValueError("set-target manifest vocabulary actions must be a sequence")
    actions: list[TimingAction] = []
    for raw_action in raw_actions:
        if not isinstance(raw_action, Mapping):
            raise ValueError("timing action metadata must be an object")
        actions.append(
            TimingAction(
                action_id=int(cast(int, raw_action["action_id"])),
                entry_delay_minutes=int(cast(int, raw_action["entry_delay_minutes"])),
                actual_exit_offset_minutes=int(
                    cast(int, raw_action["actual_exit_offset_minutes"])
                ),
            )
        )
    return TimingActionVocabulary(
        actions=tuple(actions),
        maximum_lookahead_minutes=int(
            cast(int, raw_surface["maximum_lookahead_minutes"])
        ),
    )


def _calendar_days(timestamps: np.ndarray, maximum_lookahead_minutes: int) -> int:
    first = int(timestamps[0])
    final_exit = int(timestamps[-1]) + maximum_lookahead_minutes * ONE_MINUTE_NS
    first_day = first // (MINUTES_PER_UTC_DAY * ONE_MINUTE_NS)
    final_day = final_exit // (MINUTES_PER_UTC_DAY * ONE_MINUTE_NS)
    return int(final_day - first_day + 1)


def align_cadence_replay_data(
    predictions: TimingPredictionFrame,
    store: OverWinerSetTargetStore,
) -> CadenceReplayData:
    vocabulary = action_vocabulary_from_manifest(store.manifest)
    timestamp_metadata = store.manifest.get("timestamps")
    if not isinstance(timestamp_metadata, Mapping):
        raise ValueError("set-target manifest lacks timestamp metadata")
    store_first = int(cast(int, timestamp_metadata["first"]))
    timestamp_delta = np.asarray(predictions.timestamps, dtype=np.int64) - store_first
    if bool(np.any(timestamp_delta < 0)) or bool(np.any(timestamp_delta % ONE_MINUTE_NS)):
        raise ValueError("prediction timestamps do not align to set-target store minutes")
    row_indices = np.asarray(timestamp_delta // ONE_MINUTE_NS, dtype=np.int64)
    if int(row_indices[-1]) >= store.time_rows:
        raise ValueError("prediction timestamps extend beyond the set-target store")
    target_valid = np.array(store.target_valid[row_indices], dtype=bool, copy=True)
    return CadenceReplayData(
        count_data=CadenceCountData(
            predictions=predictions,
            store_row_indices=row_indices,
            target_valid=target_valid,
            vocabulary=vocabulary,
            calendar_days=_calendar_days(
                predictions.timestamps, vocabulary.maximum_lookahead_minutes
            ),
        ),
        open_prices=store.open_prices,
        close_prices=store.close_prices,
        symbols=store.symbols,
    )


def prepare_cadence_signals(data: CadenceCountData) -> PreparedCadenceSignals:
    frame = data.predictions
    opportunity = np.asarray(frame.p_opportunity, dtype=np.float64)
    conditional = np.asarray(frame.top_conditional_probability, dtype=np.float64)
    score = opportunity * conditional
    # Rank every pair first. Applying the hurdle before ranking would silently
    # fall back to another pair whenever the global winner failed it.
    best_pair = np.argmax(score, axis=1).astype(np.int16)
    rows = np.arange(len(frame.timestamps), dtype=np.int64)
    best_score = score[rows, best_pair]
    best_opportunity = opportunity[rows, best_pair]
    has_eligible = np.asarray(
        best_opportunity > FIXED_OPPORTUNITY_HURDLE,
        dtype=bool,
    )
    top_ids = np.asarray(frame.top_action_ids)
    best_action_id = top_ids[rows, best_pair].astype(np.int16)
    best_action_id = np.where(has_eligible, best_action_id, -1).astype(np.int16)
    best_conditional = conditional[rows, best_pair]
    exit_offsets = np.zeros(len(rows), dtype=np.int16)
    for action in data.vocabulary.actions:
        exit_offsets[best_action_id == action.action_id] = action.actual_exit_offset_minutes
    execution_valid = np.zeros(len(rows), dtype=bool)
    selected_rows = rows[has_eligible]
    if len(selected_rows):
        selected_pairs = best_pair[has_eligible].astype(np.int64)
        execution_valid[has_eligible] = data.target_valid[
            selected_rows, selected_pairs
        ]
    return PreparedCadenceSignals(
        count_data=data,
        has_eligible_pair=has_eligible,
        best_pair=best_pair,
        best_action_id=best_action_id,
        best_score=best_score,
        best_p_opportunity=best_opportunity,
        best_conditional_probability=best_conditional,
        exit_offset_minutes=exit_offsets,
        execution_valid=execution_valid,
    )


def replay_cadence_count(
    prepared: PreparedCadenceSignals,
    threshold: float,
) -> CadenceCountResult:
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("cadence threshold must be finite and in [0, 1]")
    rows = len(prepared.has_eligible_pair)
    cursor = 0
    trades = 0
    invalid = 0
    while cursor < rows:
        if not bool(prepared.has_eligible_pair[cursor]) or not bool(
            prepared.best_score[cursor] >= threshold
        ):
            cursor += 1
            continue
        if not bool(prepared.execution_valid[cursor]):
            invalid += 1
            cursor += 1
            continue
        duration = int(prepared.exit_offset_minutes[cursor])
        if duration < 1:
            raise RuntimeError("eligible timing action has a non-positive reservation")
        trades += 1
        cursor += duration
    days = prepared.count_data.calendar_days
    return CadenceCountResult(
        threshold=float(threshold),
        trades=trades,
        trades_per_utc_day=trades / days,
        invalid_execution_abstentions=invalid,
    )


def _threshold_candidates(prepared: PreparedCadenceSignals) -> np.ndarray:
    usable = (
        prepared.has_eligible_pair
        & prepared.execution_valid
        & np.isfinite(prepared.best_score)
    )
    scores = np.asarray(prepared.best_score[usable], dtype=np.float64)
    if not len(scores):
        return np.asarray([1.0, 0.0], dtype=np.float64)
    unique = np.unique(scores)[::-1]
    above = np.nextafter(unique[0], np.inf)
    if above > 1.0:
        above = 1.0
    values = np.concatenate(([above], unique, [0.0]))
    return np.unique(values)[::-1]


def calibrate_cadence_thresholds(
    data: CadenceCountData,
    target_trades_per_utc_day: Sequence[float] = (1.0, 2.0, 4.0, 8.0),
    *,
    maximum_exact_thresholds: int = 5_000,
    monotonicity_audit_points: int = 257,
) -> tuple[CadenceCalibration, ...]:
    """Fit thresholds from December counts only; realized returns are not an input."""

    targets = tuple(float(value) for value in target_trades_per_utc_day)
    if not targets or any(not np.isfinite(value) or value <= 0.0 for value in targets):
        raise ValueError("target cadences must be finite and positive")
    if maximum_exact_thresholds < 2 or monotonicity_audit_points < 2:
        raise ValueError("threshold search bounds must be at least two")
    prepared = prepare_cadence_signals(data)
    thresholds = _threshold_candidates(prepared)
    cache: dict[int, CadenceCountResult] = {}

    def result_at(index: int) -> CadenceCountResult:
        if index not in cache:
            cache[index] = replay_cadence_count(prepared, float(thresholds[index]))
        return cache[index]

    search_mode: str
    if len(thresholds) <= maximum_exact_thresholds:
        search_mode = "exact_all_unique_thresholds"
        for index in range(len(thresholds)):
            result_at(index)
    else:
        usable = prepared.has_eligible_pair & prepared.execution_valid
        durations = np.unique(prepared.exit_offset_minutes[usable])
        if len(durations) != 1:
            raise ValueError(
                "exact cadence calibration exceeds its bound and heterogeneous durations "
                "do not guarantee monotone trade counts"
            )
        audit_indices = np.unique(
            np.linspace(
                0,
                len(thresholds) - 1,
                min(monotonicity_audit_points, len(thresholds)),
                dtype=np.int64,
            )
        )
        audit_counts = np.asarray(
            [result_at(int(index)).trades for index in audit_indices], dtype=np.int64
        )
        if bool(np.any(np.diff(audit_counts) < 0)):
            raise ValueError("cadence trade counts are not monotone across threshold audit")
        search_mode = "exact_monotone_binary_uniform_duration"

    calibrations: list[CadenceCalibration] = []
    for target_rate in targets:
        target_count = target_rate * data.calendar_days
        candidate_indices: Sequence[int]
        if search_mode == "exact_all_unique_thresholds":
            candidate_indices = range(len(thresholds))
        else:
            low = 0
            high = len(thresholds)
            while low < high:
                midpoint = (low + high) // 2
                if result_at(midpoint).trades >= target_count:
                    high = midpoint
                else:
                    low = midpoint + 1
            neighborhood = {max(0, low - 1), min(len(thresholds) - 1, low)}
            candidate_indices = sorted(neighborhood)
        ranked: list[tuple[tuple[float, float, int], CadenceCountResult]] = []
        for index in candidate_indices:
            result = result_at(int(index))
            error = abs(result.trades_per_utc_day - target_rate)
            ranked.append(((error, -result.threshold, result.trades), result))
        selected = min(ranked, key=lambda item: item[0])[1]
        calibrations.append(
            CadenceCalibration(
                target_trades_per_utc_day=target_rate,
                threshold=selected.threshold,
                december_trades=selected.trades,
                achieved_trades_per_utc_day=selected.trades_per_utc_day,
                absolute_cadence_error=abs(
                    selected.trades_per_utc_day - target_rate
                ),
                candidate_threshold_count=len(thresholds),
                search_mode=search_mode,
            )
        )
    return tuple(calibrations)


def _distribution(values: np.ndarray) -> DistributionSummary:
    if not len(values):
        return DistributionSummary(None, None, None, None, None, None, None, None)
    numbers = np.asarray(values, dtype=np.float64)
    return DistributionSummary(
        minimum=float(np.min(numbers)),
        q10=float(np.quantile(numbers, 0.10)),
        q25=float(np.quantile(numbers, 0.25)),
        median=float(np.median(numbers)),
        mean=float(np.mean(numbers)),
        q75=float(np.quantile(numbers, 0.75)),
        q90=float(np.quantile(numbers, 0.90)),
        maximum=float(np.max(numbers)),
    )


def _compounded_return_bps(net_bps: np.ndarray) -> float:
    if not len(net_bps):
        return 0.0
    factors = 1.0 + np.asarray(net_bps, dtype=np.float64) / 10_000.0
    if bool(np.any(~np.isfinite(factors) | (factors <= 0.0))):
        raise ValueError("trade return implies a non-positive equity factor")
    log_return = float(np.log(factors).sum())
    if log_return > np.log(np.finfo(np.float64).max) - 2.0:
        return float("inf")
    return float(np.expm1(log_return) * 10_000.0)


def _maximum_drawdown_bps(net_bps: np.ndarray) -> float:
    if not len(net_bps):
        return 0.0
    factors = 1.0 + np.asarray(net_bps, dtype=np.float64) / 10_000.0
    if bool(np.any(~np.isfinite(factors) | (factors <= 0.0))):
        raise ValueError("trade return implies a non-positive equity factor")
    log_equity = np.cumsum(np.log(factors))
    peaks = np.maximum.accumulate(np.concatenate((np.zeros(1), log_equity)))[1:]
    return float(np.max(-np.expm1(log_equity - peaks)) * 10_000.0)


def _stress_performance(net_bps: np.ndarray, extra_bps: float) -> StressPerformance:
    if not np.isfinite(extra_bps) or extra_bps < 0.0:
        raise ValueError("extra round-trip stress must be finite and non-negative")
    stressed = np.asarray(net_bps, dtype=np.float64) - extra_bps
    trades = len(stressed)
    wins = int(np.sum(stressed > 0.0))
    return StressPerformance(
        extra_round_trip_bps=float(extra_bps),
        trades=trades,
        wins=wins,
        win_rate=wins / trades if trades else None,
        sum_net_bps=float(stressed.sum()),
        compounded_return_bps=_compounded_return_bps(stressed),
        maximum_drawdown_bps=_maximum_drawdown_bps(stressed),
    )


def replay_cadence(
    data: CadenceReplayData,
    threshold: float,
    *,
    target_trades_per_utc_day: float | None = None,
    extra_stress_bps: Sequence[float] = (5.0, 10.0, 20.0),
) -> CadenceReplayResult:
    prepared = prepare_cadence_signals(data.count_data)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("cadence threshold must be finite and in [0, 1]")
    stresses = tuple(float(value) for value in extra_stress_bps)
    if len(set(stresses)) != len(stresses):
        raise ValueError("extra stress levels must be unique")
    frame = data.count_data.predictions
    cursor = 0
    invalid = 0
    trades: list[CadenceTrade] = []
    while cursor < len(frame.timestamps):
        if not bool(prepared.has_eligible_pair[cursor]) or not bool(
            prepared.best_score[cursor] >= threshold
        ):
            cursor += 1
            continue
        pair = int(prepared.best_pair[cursor])
        action_id = int(prepared.best_action_id[cursor])
        action = data.count_data.vocabulary.action(action_id)
        store_signal = int(data.count_data.store_row_indices[cursor])
        entry_row = store_signal + action.entry_delay_minutes + 1
        exit_row = store_signal + action.actual_exit_offset_minutes
        if (
            not bool(prepared.execution_valid[cursor])
            or entry_row >= len(data.open_prices)
            or exit_row >= len(data.close_prices)
        ):
            invalid += 1
            cursor += 1
            continue
        entry_price = float(data.open_prices[entry_row, pair])
        exit_price = float(data.close_prices[exit_row, pair])
        if (
            not np.isfinite(entry_price)
            or not np.isfinite(exit_price)
            or entry_price <= 0.0
            or exit_price <= 0.0
        ):
            invalid += 1
            cursor += 1
            continue
        net_bps = (exit_price / entry_price - 1.0) * 10_000.0 - BASE_ROUND_TRIP_COST_BPS
        signal_time = int(frame.timestamps[cursor])
        trades.append(
            CadenceTrade(
                signal_index=cursor,
                store_signal_index=store_signal,
                signal_time_ns=signal_time,
                entry_time_ns=signal_time
                + (action.entry_delay_minutes + 1) * ONE_MINUTE_NS,
                exit_time_ns=signal_time
                + action.actual_exit_offset_minutes * ONE_MINUTE_NS,
                pair_index=pair,
                symbol=data.symbols[pair],
                action_id=action_id,
                entry_delay_minutes=action.entry_delay_minutes,
                actual_exit_offset_minutes=action.actual_exit_offset_minutes,
                holding_minutes=action.holding_minutes,
                reservation_minutes=action.actual_exit_offset_minutes,
                score=float(prepared.best_score[cursor]),
                p_opportunity=float(prepared.best_p_opportunity[cursor]),
                conditional_action_probability=float(
                    prepared.best_conditional_probability[cursor]
                ),
                realized_net_bps=float(net_bps),
            )
        )
        cursor += action.actual_exit_offset_minutes

    for previous, current in zip(trades[:-1], trades[1:], strict=True):
        if current.signal_time_ns < previous.exit_time_ns:
            raise RuntimeError("cadence replay produced overlapping capital reservations")
        if current.entry_time_ns <= previous.exit_time_ns:
            raise RuntimeError("cadence replay produced overlapping executions")

    net = np.asarray([trade.realized_net_bps for trade in trades], dtype=np.float64)
    holding = np.asarray([trade.holding_minutes for trade in trades], dtype=np.float64)
    reservation = np.asarray(
        [trade.reservation_minutes for trade in trades], dtype=np.float64
    )
    trade_count = len(trades)
    wins = int(np.sum(net > 0.0))
    exit_days = {
        trade.exit_time_ns // (MINUTES_PER_UTC_DAY * ONE_MINUTE_NS) for trade in trades
    }
    symbol_rows: list[SymbolCadencePerformance] = []
    for symbol in data.symbols:
        selected_net = np.asarray(
            [trade.realized_net_bps for trade in trades if trade.symbol == symbol],
            dtype=np.float64,
        )
        if not len(selected_net):
            continue
        symbol_rows.append(
            SymbolCadencePerformance(
                symbol=symbol,
                trades=len(selected_net),
                trade_share=len(selected_net) / trade_count,
                wins=int(np.sum(selected_net > 0.0)),
                sum_net_bps=float(selected_net.sum()),
            )
        )
    cadence_error = (
        abs(trade_count / data.count_data.calendar_days - target_trades_per_utc_day)
        if target_trades_per_utc_day is not None
        else None
    )
    return CadenceReplayResult(
        threshold=float(threshold),
        target_trades_per_utc_day=target_trades_per_utc_day,
        calendar_days=data.count_data.calendar_days,
        trades=tuple(trades),
        trade_count=trade_count,
        trades_per_utc_day=trade_count / data.count_data.calendar_days,
        active_utc_days=len(exit_days),
        active_day_fraction=len(exit_days) / data.count_data.calendar_days,
        wins=wins,
        win_rate=wins / trade_count if trade_count else None,
        sum_net_bps=float(net.sum()),
        compounded_return_bps=_compounded_return_bps(net),
        mean_trade_net_bps=float(np.mean(net)) if trade_count else None,
        median_trade_net_bps=float(np.median(net)) if trade_count else None,
        maximum_drawdown_bps=_maximum_drawdown_bps(net),
        occupied_exposure_fraction=float(reservation.sum())
        / (data.count_data.calendar_days * MINUTES_PER_UTC_DAY),
        holding_minutes=_distribution(holding),
        reservation_minutes=_distribution(reservation),
        by_symbol=tuple(symbol_rows),
        maximum_symbol_trade_share=max(
            (row.trade_share for row in symbol_rows), default=0.0
        ),
        invalid_execution_abstentions=invalid,
        stresses=tuple(_stress_performance(net, stress) for stress in stresses),
        absolute_cadence_error=cadence_error,
    )


def evaluate_cadence_gate(
    result: CadenceReplayResult,
    *,
    minimum_trades: int = 30,
    maximum_drawdown_bps: float = 500.0,
    maximum_symbol_trade_share: float = 0.50,
    required_extra_stress_bps: float = 10.0,
) -> CadenceGateDecision:
    if minimum_trades < 1:
        raise ValueError("minimum_trades must be positive")
    if maximum_drawdown_bps < 0.0 or not np.isfinite(maximum_drawdown_bps):
        raise ValueError("maximum drawdown gate must be finite and non-negative")
    if not 0.0 < maximum_symbol_trade_share <= 1.0:
        raise ValueError("maximum symbol share gate must be in (0, 1]")
    stress = next(
        (
            item
            for item in result.stresses
            if np.isclose(item.extra_round_trip_bps, required_extra_stress_bps)
        ),
        None,
    )
    if stress is None:
        raise ValueError("required stress result is absent from cadence replay")
    reasons: list[str] = []
    if result.trade_count < minimum_trades:
        reasons.append("insufficient_trades")
    if result.compounded_return_bps <= 0.0:
        reasons.append("non_positive_compounded_return")
    if result.maximum_drawdown_bps > maximum_drawdown_bps:
        reasons.append("maximum_drawdown_exceeded")
    if result.maximum_symbol_trade_share > maximum_symbol_trade_share:
        reasons.append("maximum_symbol_share_exceeded")
    if stress.compounded_return_bps <= 0.0:
        reasons.append("non_positive_required_stress_return")
    return CadenceGateDecision(
        passed=not reasons,
        reasons=tuple(reasons),
        minimum_trades=minimum_trades,
        maximum_drawdown_bps=maximum_drawdown_bps,
        maximum_symbol_trade_share=maximum_symbol_trade_share,
        required_extra_stress_bps=required_extra_stress_bps,
    )


__all__ = [
    "BASE_ROUND_TRIP_COST_BPS",
    "CadenceCalibration",
    "CadenceCountData",
    "CadenceCountResult",
    "CadenceGateDecision",
    "CadenceReplayData",
    "CadenceReplayResult",
    "CadenceTrade",
    "DistributionSummary",
    "FIXED_OPPORTUNITY_HURDLE",
    "PreparedCadenceSignals",
    "StressPerformance",
    "SymbolCadencePerformance",
    "TimingAction",
    "TimingActionVocabulary",
    "TimingPredictionFrame",
    "action_vocabulary_from_manifest",
    "align_cadence_replay_data",
    "calibrate_cadence_thresholds",
    "evaluate_cadence_gate",
    "load_timing_prediction_frame",
    "prepare_cadence_signals",
    "replay_cadence",
    "replay_cadence_count",
    "sha256_file",
]

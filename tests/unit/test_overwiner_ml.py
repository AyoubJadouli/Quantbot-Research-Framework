from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from quantbot.ml.overwiner import (
    LOSS_LEVELS_BPS,
    ONE_MINUTE_NS,
    PAIR_COUNT,
    PROFIT_LEVELS_BPS,
    QUANTILE_LEVELS,
    OverWinerArrayStore,
    OverWinerChunkDataset,
    OverWinerHistoryDataset,
    OverWinerModelOutput,
    fit_train_only_robust_scaler,
    purged_chronological_split,
    purged_train_calibration_test_split,
    validate_overwiner_output,
)


def _panel(rows: int = 8, features: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.arange(rows * PAIR_COUNT * features, dtype=np.float32).reshape(
        rows, PAIR_COUNT, features
    )
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS
    availability = np.ones((rows, PAIR_COUNT), dtype=bool)
    return values, timestamps, availability


def _store(tmp_path: Path, timestamps: np.ndarray | None = None) -> OverWinerArrayStore:
    features, default_timestamps, availability = _panel(rows=8)
    if timestamps is not None:
        default_timestamps = timestamps
        features = features[: len(timestamps)]
        availability = availability[: len(timestamps)]
    targets = {
        "winner_symbol_id": np.arange(len(features), dtype=np.int16) % PAIR_COUNT,
        "terminal_net_bps": np.zeros((len(features), PAIR_COUNT, 4), dtype=np.float32),
    }
    return OverWinerArrayStore.create(
        tmp_path / "store",
        features=features,
        timestamps=default_timestamps,
        availability=availability,
        targets=targets,
        symbols=[f"PAIR{index}USDT" for index in range(PAIR_COUNT)],
        feature_names=["return_bps", "volume_z"],
    )


def test_store_uses_memmaps_and_keeps_targets_separate(tmp_path: Path) -> None:
    store = _store(tmp_path)

    assert isinstance(store.features, np.memmap)
    assert isinstance(store.timestamps, np.memmap)
    assert isinstance(store.availability, np.memmap)
    assert store.features.shape == (8, PAIR_COUNT, 2)
    assert set(store.targets) == {"terminal_net_bps", "winner_symbol_id"}
    assert (store.root / "features.npy").exists()
    assert (store.root / "targets" / "winner_symbol_id.npy").exists()
    assert not (store.root / "winner_symbol_id.npy").exists()

    reopened = OverWinerArrayStore.open(store.root)
    np.testing.assert_array_equal(reopened.features, store.features)
    np.testing.assert_array_equal(reopened.targets["winner_symbol_id"], np.arange(8) % 10)


def test_store_rejects_nonfinite_available_feature_and_wrong_pair_count(tmp_path: Path) -> None:
    features, timestamps, availability = _panel()
    features[2, 3, 0] = np.nan
    with pytest.raises(ValueError, match="available feature"):
        OverWinerArrayStore.create(
            tmp_path / "bad_finite",
            features=features,
            timestamps=timestamps,
            availability=availability,
            targets={},
            symbols=[f"P{index}" for index in range(PAIR_COUNT)],
            feature_names=["a", "b"],
        )

    with pytest.raises(ValueError, match="shape"):
        OverWinerArrayStore.create(
            tmp_path / "bad_pairs",
            features=np.zeros((8, 9, 2), dtype=np.float32),
            timestamps=timestamps,
            availability=np.ones((8, 9), dtype=bool),
            targets={},
            symbols=[f"P{index}" for index in range(9)],
            feature_names=["a", "b"],
        )


def test_history_dataset_is_lazy_causal_and_resets_expanding_history_at_gaps(
    tmp_path: Path,
) -> None:
    timestamps = np.array([0, 1, 2, 4, 5, 6, 7, 8], dtype=np.int64) * ONE_MINUTE_NS
    store = _store(tmp_path, timestamps=timestamps)

    fixed = OverWinerHistoryDataset(store, history_length=3)
    first = fixed[0]
    assert first["history_start_index"] == 0
    assert first["history_end_index"] == 2
    assert np.shares_memory(first["features"], store.features)
    np.testing.assert_array_equal(first["timestamps"], timestamps[:3])
    assert first["targets"]["winner_symbol_id"] == 2

    expanding = OverWinerHistoryDataset(store, history_length=None, end_indices=[5])
    sample = expanding[0]
    assert sample["history_start_index"] == 3
    assert sample["history_end_index"] == 5
    np.testing.assert_array_equal(sample["timestamps"], timestamps[3:6])

    with pytest.raises(ValueError, match="crosses a timestamp gap"):
        OverWinerHistoryDataset(store, history_length=4, end_indices=[4])


def test_stateful_chunks_are_chronological_and_never_cross_a_gap(tmp_path: Path) -> None:
    timestamps = np.array([0, 1, 2, 4, 5, 6, 7, 8], dtype=np.int64) * ONE_MINUTE_NS
    chunks = OverWinerChunkDataset(_store(tmp_path, timestamps), chunk_length=2)

    assert [(start, stop, reset) for start, stop, reset in chunks.ranges] == [
        (0, 2, True),
        (2, 3, False),
        (3, 5, True),
        (5, 7, False),
        (7, 8, False),
    ]
    assert chunks[0]["reset_state"] is True
    assert chunks[1]["reset_state"] is False
    assert chunks[2]["reset_state"] is True
    for item in range(len(chunks)):
        values = np.asarray(chunks[item]["timestamps"])
        if len(values) > 1:
            assert np.all(np.diff(values) == ONE_MINUTE_NS)


def test_purged_splits_enforce_sixty_minutes_and_timestamp_boundaries() -> None:
    timestamps = np.arange(241, dtype=np.int64) * ONE_MINUTE_NS
    split = purged_chronological_split(
        timestamps,
        test_start=120 * ONE_MINUTE_NS,
        test_end=181 * ONE_MINUTE_NS,
    )

    assert split.train_idx[-1] == 59
    assert split.purged_idx[0] == 60
    assert split.purged_idx[-1] == 119
    assert split.test_idx[0] == 120
    assert split.test_idx[-1] == 180
    with pytest.raises(ValueError, match="at least 60"):
        purged_chronological_split(
            timestamps, test_start=120 * ONE_MINUTE_NS, purge_minutes=59
        )

    three_way = purged_train_calibration_test_split(
        timestamps,
        calibration_start=90 * ONE_MINUTE_NS,
        test_start=180 * ONE_MINUTE_NS,
        test_end=241 * ONE_MINUTE_NS,
    )
    assert three_way.train_idx[-1] == 29
    assert three_way.calibration_idx[0] == 90
    assert three_way.calibration_idx[-1] == 119
    assert three_way.test_idx[0] == 180


def test_robust_scaler_fits_training_rows_only_and_masks_unavailable_values() -> None:
    features, _, availability = _panel(rows=5, features=1)
    features[:2, :, 0] = np.array([0.0, 2.0])[:, None]
    features[2:, :, 0] = 1_000_000.0
    availability[0, 3] = False
    features[0, 3, 0] = 99_000_000.0

    scaler = fit_train_only_robust_scaler(
        features, np.array([0, 1]), availability=availability
    )
    changed = features.copy()
    changed[2:, :, 0] = -1_000_000_000.0
    repeated = fit_train_only_robust_scaler(
        changed, np.array([0, 1]), availability=availability
    )

    np.testing.assert_array_equal(scaler.median, repeated.median)
    np.testing.assert_array_equal(scaler.scale, repeated.scale)
    assert scaler.median[0, 0] == pytest.approx(1.0)
    assert scaler.median[3, 0] == pytest.approx(2.0)
    transformed = scaler.transform(features[:1], availability=availability[:1])
    assert transformed.dtype == np.float32
    assert transformed[0, 3, 0] == 0.0


def _valid_output(batch: int = 2) -> OverWinerModelOutput:
    quantiles = np.broadcast_to(
        np.arange(len(QUANTILE_LEVELS), dtype=np.float32),
        (batch, PAIR_COUNT, len(QUANTILE_LEVELS)),
    ).copy()
    probability_ge = np.broadcast_to(
        np.linspace(0.9, 0.1, len(PROFIT_LEVELS_BPS), dtype=np.float32),
        (batch, PAIR_COUNT, len(PROFIT_LEVELS_BPS)),
    ).copy()
    probability_le = np.broadcast_to(
        np.linspace(0.1, 0.5, len(LOSS_LEVELS_BPS), dtype=np.float32),
        (batch, PAIR_COUNT, len(LOSS_LEVELS_BPS)),
    ).copy()
    expected = np.full((batch, PAIR_COUNT), 4.0, dtype=np.float32)
    return OverWinerModelOutput(
        net_quantiles_bps=quantiles,
        probability_net_ge=probability_ge,
        probability_net_le=probability_le,
        expected_net_bps=expected,
        cvar_05_bps=np.full_like(expected, -4.0),
        cvar_10_bps=np.full_like(expected, -2.0),
        lower_confidence_bound_bps=np.full_like(expected, 1.0),
        uncertainty_bps=np.full_like(expected, 0.5),
        data_valid=np.ones((batch, PAIR_COUNT), dtype=bool),
        selected_symbol_id=np.array([-1, 3][:batch], dtype=np.int16),
    )


def test_output_schema_accepts_coherent_distributions_and_no_trade() -> None:
    validate_overwiner_output(_valid_output())


@pytest.mark.parametrize(
    "failure", ["quantile", "profit_probability", "invalid_pair", "incomplete_panel"]
)
def test_output_schema_rejects_incoherent_or_unsafe_outputs(failure: str) -> None:
    output = _valid_output()
    if failure == "quantile":
        output.net_quantiles_bps[0, 0, 4] = -1.0
        match = "quantiles"
    elif failure == "profit_probability":
        output.probability_net_ge[0, 0, 3] = 0.95
        match = "higher profit"
    elif failure == "invalid_pair":
        output.data_valid[1, 3] = False
        match = "unavailable pair"
    else:
        output.data_valid[1, 4] = False
        match = "incomplete ten-pair panel"
    with pytest.raises(ValueError, match=match):
        validate_overwiner_output(output)

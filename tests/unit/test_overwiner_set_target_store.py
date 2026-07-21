from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_opportunity_surface import (
    NearOptimalPointConfig,
    OpportunitySurfaceSchema,
    build_opportunity_surface_targets,
    extract_near_optimal_opportunity_points,
)
from quantbot.ml.overwiner_set_target_store import (
    ACTION_CAPACITY,
    ACTION_INDEX_SENTINEL,
    UNIQUE_ACTION_COUNT,
    OverWinerSetTargetStore,
    build_direct_set_target_chunk,
    iter_direct_set_target_chunks,
)
from quantbot.ml.overwiner_set_valued import (
    OpportunityActionVocabulary,
    encode_acceptable_action_masks,
)


def _prices(
    rows: int = 100,
    *,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    innovations = rng.normal(0.0, 0.0015, size=(rows, PAIR_COUNT))
    closes = 100.0 * np.exp(np.cumsum(innovations, axis=0))
    opens = np.vstack([np.full((1, PAIR_COUNT), 100.0), closes[:-1]])
    availability = np.ones((rows, PAIR_COUNT), dtype=bool)
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS
    return opens, closes, availability, timestamps


def _dense_expected(
    *,
    opens: np.ndarray,
    closes: np.ndarray,
    availability: np.ndarray,
    timestamps: np.ndarray,
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray]:
    schema = OpportunitySurfaceSchema()
    surface = build_opportunity_surface_targets(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
        decision_start=start,
        decision_stop=stop,
    )
    points = extract_near_optimal_opportunity_points(
        surface,
        config=NearOptimalPointConfig(
            maximum_additional_points=5,
            minimum_net_bps=30.0,
            maximum_regret_bps=20.0,
            nearby_entry_minutes=1,
            nearby_exit_minutes=3,
        ),
    )
    encoded = encode_acceptable_action_masks(points)
    valid = surface.complete_surface_mask
    expected = np.full(
        (stop - start, PAIR_COUNT, ACTION_CAPACITY),
        ACTION_INDEX_SENTINEL,
        dtype=np.uint8,
    )
    for row in range(stop - start):
        for pair in range(PAIR_COUNT):
            if not valid[row, pair]:
                continue
            action_ids = np.flatnonzero(encoded.acceptable_action_mask[row, pair, 1:]) + 1
            expected[row, pair, : len(action_ids)] = action_ids.astype(np.uint8)
    return expected, valid


@pytest.mark.parametrize("chunk_size", [1, 3, 11, 29])
def test_direct_unique_actions_match_dense_oracle_across_chunk_sizes(
    chunk_size: int,
) -> None:
    opens, closes, availability, timestamps = _prices(rows=103, seed=29)
    decision_count = 35
    expected_ids, expected_valid = _dense_expected(
        opens=opens,
        closes=closes,
        availability=availability,
        timestamps=timestamps,
        start=0,
        stop=decision_count,
    )

    chunks = list(
        iter_direct_set_target_chunks(
            open_prices=opens,
            close_prices=closes,
            availability=availability,
            timestamps=timestamps,
            chunk_size=chunk_size,
            decision_count=decision_count,
        )
    )
    actual_ids = np.concatenate(
        [chunk.acceptable_action_indices for chunk in chunks], axis=0
    )
    actual_valid = np.concatenate([chunk.target_valid for chunk in chunks], axis=0)

    np.testing.assert_array_equal(actual_ids, expected_ids)
    np.testing.assert_array_equal(actual_valid, expected_valid)
    np.testing.assert_array_equal(
        np.concatenate([chunk.decision_indices for chunk in chunks]),
        np.arange(decision_count, dtype=np.int64),
    )


def test_direct_matches_dense_with_pair_gaps_timestamp_gap_and_incomplete_tail() -> None:
    opens, closes, availability, timestamps = _prices(rows=96, seed=37)
    availability[18, 2] = False
    opens[18, 2] = np.nan
    closes[18, 2] = np.nan
    timestamps[52:] += ONE_MINUTE_NS
    expected_ids, expected_valid = _dense_expected(
        opens=opens,
        closes=closes,
        availability=availability,
        timestamps=timestamps,
        start=5,
        stop=96,
    )

    direct = build_direct_set_target_chunk(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        decision_start=5,
        decision_stop=96,
    )

    np.testing.assert_array_equal(direct.acceptable_action_indices, expected_ids)
    np.testing.assert_array_equal(direct.target_valid, expected_valid)
    assert not direct.target_valid[-1].any()
    assert np.all(direct.acceptable_action_indices[-1] == ACTION_INDEX_SENTINEL)


def test_equal_return_ties_match_dense_later_point_rule_then_erase_anchor_rank() -> None:
    rows = 80
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float64)
    closes = np.full((rows, PAIR_COUNT), 100.6, dtype=np.float64)
    availability = np.ones_like(opens, dtype=bool)
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS
    expected_ids, expected_valid = _dense_expected(
        opens=opens,
        closes=closes,
        availability=availability,
        timestamps=timestamps,
        start=0,
        stop=3,
    )

    direct = build_direct_set_target_chunk(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        decision_stop=3,
    )

    np.testing.assert_array_equal(direct.acceptable_action_indices, expected_ids)
    np.testing.assert_array_equal(direct.target_valid, expected_valid)
    for action_set in direct.acceptable_action_indices.reshape(-1, ACTION_CAPACITY):
        populated = action_set[action_set != ACTION_INDEX_SENTINEL]
        assert np.all(np.diff(populated.astype(np.int16)) > 0)
    vocabulary = OpportunityActionVocabulary.from_schema(OpportunitySurfaceSchema())
    assert vocabulary.action_count == UNIQUE_ACTION_COUNT + 1
    # The dense anchor is action 140 under a complete tie, but storage is a
    # canonical set: its location/rank is deliberately unrecoverable.
    assert 140 in direct.acceptable_action_indices[0, 0]
    populated = direct.acceptable_action_indices[0, 0]
    populated = populated[populated != ACTION_INDEX_SENTINEL]
    assert populated[-1] == 140


def test_valid_empty_and_invalid_targets_share_sentinel_but_not_validity() -> None:
    rows = 70
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float64)
    closes = opens.copy()  # -21 bps net for every action: complete empty set.
    availability = np.ones_like(opens, dtype=bool)
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS

    direct = build_direct_set_target_chunk(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
    )

    assert direct.target_valid[0].all()
    assert not direct.target_valid[-1].any()
    assert direct.target_valid[:-68].all()
    assert not direct.target_valid[-68:].any()
    assert np.all(direct.acceptable_action_indices[0] == ACTION_INDEX_SENTINEL)
    assert np.all(direct.acceptable_action_indices[-1] == ACTION_INDEX_SENTINEL)


def test_strict_30_bps_floor_and_21_bps_fee_match_dense_float32_ranking() -> None:
    rows = 80
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float64)
    closes = opens.copy()
    closes[2, 0] = 100.51  # 51 gross bps, nominally exactly 30 after fee.
    closes[3, 0] = 100.511  # 51.1 gross bps, strictly above 30 after fee.
    availability = np.ones_like(opens, dtype=bool)
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS
    expected_ids, expected_valid = _dense_expected(
        opens=opens,
        closes=closes,
        availability=availability,
        timestamps=timestamps,
        start=0,
        stop=1,
    )

    direct = build_direct_set_target_chunk(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        decision_stop=1,
    )

    np.testing.assert_array_equal(direct.acceptable_action_indices, expected_ids)
    np.testing.assert_array_equal(direct.target_valid, expected_valid)
    vocabulary = OpportunityActionVocabulary.from_schema(OpportunitySurfaceSchema())
    exact_floor_id = vocabulary.index_for_point(0, 2)
    above_floor_id = vocabulary.index_for_point(0, 3)
    assert exact_floor_id not in direct.acceptable_action_indices[0, 0]
    assert above_floor_id in direct.acceptable_action_indices[0, 0]


def test_direct_generator_rejects_contract_drift() -> None:
    opens, closes, availability, timestamps = _prices(rows=80)

    with pytest.raises(ValueError, match="frozen default"):
        build_direct_set_target_chunk(
            open_prices=opens,
            close_prices=closes,
            availability=availability,
            timestamps=timestamps,
            schema=OpportunitySurfaceSchema(entry_delays_minutes=(0,)),
        )
    with pytest.raises(ValueError, match="frozen 30-bps"):
        build_direct_set_target_chunk(
            open_prices=opens,
            close_prices=closes,
            availability=availability,
            timestamps=timestamps,
            point_config=NearOptimalPointConfig(minimum_net_bps=0.0),
        )


def _create_store(path: Path) -> OverWinerSetTargetStore:
    opens, closes, availability, timestamps = _prices(rows=74, seed=41)
    decisions = 6
    direct = build_direct_set_target_chunk(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        decision_stop=decisions,
    )
    return OverWinerSetTargetStore.create(
        path,
        acceptable_action_indices=direct.acceptable_action_indices,
        target_valid=direct.target_valid,
        open_prices=opens[:decisions].astype(np.float32),
        close_prices=closes[:decisions].astype(np.float32),
        timestamps=timestamps[:decisions],
        symbols=tuple(f"PAIR{pair}" for pair in range(PAIR_COUNT)),
        provenance={
            "base_array_manifest_sha256": "a" * 64,
            "source_files": [{"sha256": "b" * 64}],
        },
    )


def test_immutable_store_round_trip_manifest_hashes_and_histograms(tmp_path: Path) -> None:
    path = tmp_path / "set-store"
    store = _create_store(path)

    assert store.time_rows == 6
    assert store.acceptable_action_indices.dtype == np.dtype("uint8")
    assert store.target_valid.dtype == np.dtype("bool")
    assert store.open_prices.dtype == np.dtype("float32")
    assert store.close_prices.dtype == np.dtype("float32")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["immutable"] is True
    assert manifest["authority"] == "target_only_no_pair_selection_no_runtime_action"
    assert manifest["action_index_sentinel"] == 255
    assert len(manifest["vocabulary"]["actions"]) == UNIQUE_ACTION_COUNT
    assert len(manifest["vocabulary"]["actions_sha256"]) == 64
    assert manifest["provenance"]["base_array_manifest_sha256"] == "a" * 64
    for metadata in manifest["arrays"].values():
        assert len(metadata["sha256"]) == 64
    histogram = manifest["histograms"]["retained_count_histogram_on_valid_targets"]
    assert sum(histogram.values()) == int(store.target_valid.sum())
    counts = (store.acceptable_action_indices != ACTION_INDEX_SENTINEL).sum(axis=-1)
    naive_global = {
        str(count): int(np.count_nonzero(store.target_valid & (counts == count)))
        for count in range(ACTION_CAPACITY + 1)
    }
    naive_by_symbol = {
        symbol: {
            str(count): int(
                np.count_nonzero(store.target_valid[:, pair] & (counts[:, pair] == count))
            )
            for count in range(ACTION_CAPACITY + 1)
        }
        for pair, symbol in enumerate(store.symbols)
    }
    naive_actions = {
        str(action): int(np.count_nonzero(store.acceptable_action_indices == action))
        for action in range(1, UNIQUE_ACTION_COUNT + 1)
    }
    assert histogram == naive_global
    assert manifest["histograms"]["retained_count_histogram_by_symbol"] == naive_by_symbol
    assert manifest["histograms"]["retained_action_id_histogram"] == naive_actions

    reopened = OverWinerSetTargetStore.open(path)
    np.testing.assert_array_equal(
        reopened.acceptable_action_indices, store.acceptable_action_indices
    )
    with pytest.raises(FileExistsError, match="already exists"):
        _create_store(path)


def test_store_hash_verification_detects_array_mutation(tmp_path: Path) -> None:
    path = tmp_path / "set-store"
    _create_store(path)
    with (path / "target_valid.npy").open("ab") as handle:
        handle.write(b"tamper")

    with pytest.raises(ValueError, match="array hash mismatch"):
        OverWinerSetTargetStore.open(path)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda payload: payload.__setitem__("paper_research_only", False), "paper_research"),
        (lambda payload: payload.__setitem__("authority", "runtime_action"), "authority"),
        (lambda payload: payload.__setitem__("point_capacity", 7), "point_capacity"),
        (lambda payload: payload.__setitem__("action_index_sentinel", 0), "sentinel"),
        (
            lambda payload: payload["surface_schema"].__setitem__(
                "base_round_trip_cost_bps", 20.0
            ),
            "surface schema",
        ),
        (
            lambda payload: payload["point_config"].__setitem__("minimum_net_bps", 0.0),
            "point config",
        ),
        (
            lambda payload: payload["vocabulary"]["actions"][0].__setitem__(
                "action_id", 2
            ),
            "action vocabulary",
        ),
        (
            lambda payload: payload["vocabulary"].__setitem__(
                "actions_sha256", "0" * 64
            ),
            "action vocabulary",
        ),
    ],
)
def test_store_rejects_manifest_contract_corruption(
    tmp_path: Path,
    mutation: Callable[[dict[str, Any]], None],
    match: str,
) -> None:
    path = tmp_path / "set-store"
    _create_store(path)
    manifest_path = path / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutation(payload)
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        OverWinerSetTargetStore.open(path)


def test_store_rejects_noncanonical_or_invalid_action_ids(tmp_path: Path) -> None:
    indices = np.full((1, PAIR_COUNT, ACTION_CAPACITY), ACTION_INDEX_SENTINEL, dtype=np.uint8)
    valid = np.ones((1, PAIR_COUNT), dtype=bool)
    indices[0, 0, :2] = [5, 3]
    prices = np.full((1, PAIR_COUNT), 100.0, dtype=np.float32)

    with pytest.raises(ValueError, match="strictly ascending"):
        OverWinerSetTargetStore.create(
            tmp_path / "bad",
            acceptable_action_indices=indices,
            target_valid=valid,
            open_prices=prices,
            close_prices=prices,
            timestamps=np.array([0], dtype=np.int64),
            symbols=tuple(f"PAIR{pair}" for pair in range(PAIR_COUNT)),
            provenance={},
        )

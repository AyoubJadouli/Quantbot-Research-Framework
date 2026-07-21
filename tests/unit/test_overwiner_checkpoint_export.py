from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from quantbot.ml.overwiner import OverWinerArrayStore, TrainOnlyRobustScaler
from quantbot.ml.overwiner_checkpoint_export import export_checkpoint_predictions
from quantbot.ml.overwiner_model import OverWinerModelConfig, OverWinerSequenceModel
from quantbot.ml.overwiner_training import predict_statefully, state_dict_to_cpu


def _timestamp_iso(timestamp_ns: int) -> str:
    return str(np.datetime64(timestamp_ns, "ns")) + "Z"


def _fixture(tmp_path: Path, *, trade_authorized: bool = False) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(17)
    rows = 9
    features = rng.normal(size=(rows, 10, 44)).astype(np.float32)
    timestamps = np.arange(rows, dtype=np.int64) * 60_000_000_000
    availability = np.ones((rows, 10), dtype=bool)
    store = OverWinerArrayStore.create(
        tmp_path / "store",
        features=features,
        timestamps=timestamps,
        availability=availability,
        symbols=[f"PAIR{index}" for index in range(10)],
        feature_names=[f"feature_{index}" for index in range(44)],
        targets={},
    )
    scaler = TrainOnlyRobustScaler.fit(features, np.arange(5), availability=availability)
    config = OverWinerModelConfig(
        architecture="hybrid_parallel",
        pair_embedding_size=3,
        hidden_size=5,
        head_size=7,
        dropout=0.0,
        seed=91,
    )
    model = OverWinerSequenceModel(config).eval()
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": state_dict_to_cpu(model),
            # A deliberately future-derived state must never affect the export.
            "recurrent_state_after_dataset": model.initial_state(1, torch.device("cpu")),
            "state_after_timestamp_ns": int(timestamps[-1]),
            "scaler_median": torch.from_numpy(scaler.median.copy()),
            "scaler_scale": torch.from_numpy(scaler.scale.copy()),
            "scaler_clip": scaler.clip,
            "model_config": model.metadata(),
            "training_seed": config.seed,
            "training_epochs": 2,
            "research_only": True,
            "trade_authorized": trade_authorized,
        },
        checkpoint,
    )
    split = {
        "policy_validation": {
            "start_index": 5,
            "stop_index_exclusive": 9,
            "rows": 4,
            "start": _timestamp_iso(int(timestamps[5])),
            "end_inclusive": _timestamp_iso(int(timestamps[8])),
        }
    }
    split_file = tmp_path / "splits.json"
    split_file.write_text(json.dumps(split), encoding="utf-8")
    return store.root, checkpoint, split_file


def test_export_replays_causal_history_and_ignores_persisted_future_state(tmp_path: Path) -> None:
    store_dir, checkpoint, split_file = _fixture(tmp_path)
    output = tmp_path / "predictions.npz"
    evidence = export_checkpoint_predictions(
        checkpoint_path=checkpoint,
        dataset_dir=store_dir,
        split_file=split_file,
        split_name="policy_validation",
        output_path=output,
        chunk_length=2,
    )

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = OverWinerModelConfig(**payload["model_config"]["config"])
    expected_model = OverWinerSequenceModel(config).eval()
    expected_model.load_state_dict(payload["model_state_dict"], strict=True)
    scaler = TrainOnlyRobustScaler(
        median=payload["scaler_median"].numpy(),
        scale=payload["scaler_scale"].numpy(),
        clip=float(payload["scaler_clip"]),
    )
    store = OverWinerArrayStore.open(store_dir)
    expected = predict_statefully(
        expected_model,
        features=store.features,
        availability=store.availability,
        scaler=scaler,
        context_start=0,
        prediction_start=5,
        prediction_stop=9,
        chunk_length=2,
        device=torch.device("cpu"),
    )
    with np.load(output, allow_pickle=False) as actual:
        np.testing.assert_array_equal(actual["timestamps_ns"], store.timestamps[5:9])
        for name, values in expected.items():
            np.testing.assert_allclose(actual[name], values, rtol=0.0, atol=0.0)

    assert evidence.persisted_recurrent_state_used is False
    assert evidence.target_arrays_read is False
    assert evidence.operational_action == "NO_TRADE"
    assert json.loads(output.with_suffix(".json").read_text())["rows"] == 4


def test_export_rejects_checkpoint_with_trade_authority(tmp_path: Path) -> None:
    store_dir, checkpoint, split_file = _fixture(tmp_path, trade_authorized=True)
    with pytest.raises(ValueError, match="research-only"):
        export_checkpoint_predictions(
            checkpoint_path=checkpoint,
            dataset_dir=store_dir,
            split_file=split_file,
            split_name="policy_validation",
            output_path=tmp_path / "predictions.npz",
        )


def test_export_rejects_split_timestamp_mismatch(tmp_path: Path) -> None:
    store_dir, checkpoint, split_file = _fixture(tmp_path)
    split = json.loads(split_file.read_text(encoding="utf-8"))
    split["policy_validation"]["start"] = "2099-01-01T00:00:00.000000000Z"
    split_file.write_text(json.dumps(split), encoding="utf-8")
    with pytest.raises(ValueError, match="start timestamp"):
        export_checkpoint_predictions(
            checkpoint_path=checkpoint,
            dataset_dir=store_dir,
            split_file=split_file,
            split_name="policy_validation",
            output_path=tmp_path / "predictions.npz",
        )

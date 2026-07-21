from __future__ import annotations

import numpy as np
import torch

from quantbot.ml.overwiner import TrainOnlyRobustScaler
from quantbot.ml.overwiner_architecture_screen import CANONICAL_ACTION_COORDINATES
from scripts import screen_overwiner_architectures as runner


def _data(rows: int = 256) -> runner.ScreenData:
    return runner.ScreenData(
        features=np.zeros((rows, 10, 44), dtype=np.float32),
        timestamps=np.arange(rows, dtype=np.int64) * runner.ONE_MINUTE_NS,
        availability=np.ones((rows, 10), dtype=bool),
        open_prices=np.full((rows, 10), 100.0, dtype=np.float32),
        close_prices=np.full((rows, 10), 101.0, dtype=np.float32),
        target_valid=np.ones((rows, 10), dtype=bool),
        symbols=tuple(f"PAIR{pair}" for pair in range(10)),
        feature_names=tuple(f"feature_{index}" for index in range(44)),
        coordinates=CANONICAL_ACTION_COORDINATES,
    )


def test_target_surface_uses_delayed_open_future_close_and_one_21bps_fee() -> None:
    targets = runner._target_surfaces(_data(), np.asarray([0], dtype=np.int64))

    assert targets.shape == (1, 10, 140)
    np.testing.assert_allclose(targets, (101.0 / 100.0 - 1.0) * 10_000.0 - 21.0)


def test_feature_window_cannot_read_after_the_decision() -> None:
    data = _data()
    data.features[127, :, :] = 3.0
    scaler = TrainOnlyRobustScaler(
        median=np.zeros((10, 44), dtype=np.float32),
        scale=np.ones((10, 44), dtype=np.float32),
    )
    before = runner._window_batch(
        data,
        scaler,
        np.asarray([127], dtype=np.int64),
        torch.device("cpu"),
    )
    data.features[128, :, :] = 11.0
    after = runner._window_batch(
        data,
        scaler,
        np.asarray([127], dtype=np.int64),
        torch.device("cpu"),
    )

    assert before.shape == (1, 128, 10, 44)
    torch.testing.assert_close(before, after)
    assert float(before[0, -1, 0, 0]) == 3.0


def test_frozen_fold_sample_is_unique_distributed_and_target_safe() -> None:
    fold = runner.FROZEN_FOLDS[0]
    positions = runner._fit_positions(fold, sample_count=4096, seed=20260760)

    assert len(positions) == len(np.unique(positions)) == 4096
    assert int(positions.min()) >= 127
    assert int(positions.max()) < fold.fit_stop
    assert int(positions.max()) + 68 < fold.validation_start


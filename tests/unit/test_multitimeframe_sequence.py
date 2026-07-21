from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from quantbot.ml.multitimeframe_sequence import (
    SEQUENCE_FIELDS,
    TIMEFRAME_ORDER,
    MultiTimeframeSequenceModel,
    SequenceModelConfig,
    frame_to_tensor,
    multitask_loss,
    tensor_feature_columns,
)


@pytest.mark.parametrize("architecture", ["gru", "lstm", "transformer"])
def test_all_sequence_architectures_share_output_contract(architecture: str) -> None:
    model = MultiTimeframeSequenceModel(
        SequenceModelConfig(architecture=architecture, hidden_size=32), symbol_count=3
    )
    outputs = model(torch.randn(4, 6, 5, 14), torch.tensor([0, 1, 2, 0]))
    assert outputs["viability_logit"].shape == (4,)
    assert outputs["horizon_logits"].shape == (4, 7)
    assert outputs["take_profit_logits"].shape == (4, 5)
    assert outputs["stop_loss_logits"].shape == (4, 5)
    assert outputs["timeframe_weights"].shape == (4, 6)
    assert torch.allclose(outputs["timeframe_weights"].sum(dim=1), torch.ones(4))


def test_frame_to_tensor_orders_lags_oldest_to_newest() -> None:
    payload = {column: [float(index)] for index, column in enumerate(tensor_feature_columns())}
    tensor = frame_to_tensor(pd.DataFrame(payload))
    assert tensor.shape == (1, len(TIMEFRAME_ORDER), 5, len(SEQUENCE_FIELDS))
    assert tensor[0, 0, 0, 0] == payload["1m_lag5_open_distance_bps"][0]
    assert tensor[0, 0, -1, 0] == payload["1m_lag1_open_distance_bps"][0]


def test_multitask_loss_is_finite() -> None:
    model = MultiTimeframeSequenceModel(SequenceModelConfig(architecture="gru"), 3)
    outputs = model(torch.randn(3, 6, 5, 14), torch.tensor([0, 1, 2]))
    batch = {
        "viable": torch.tensor([1.0, 0.0, 1.0]),
        "horizon": torch.tensor([0, 1, 2]),
        "take_profit": torch.tensor([0, 1, 2]),
        "stop_loss": torch.tensor([0, 1, 2]),
        "future_max": torch.tensor([1.0, 0.0, 1.5]),
        "net": torch.tensor([0.2, -0.3, 0.4]),
    }
    loss, parts = multitask_loss(outputs, batch)
    assert np.isfinite(float(loss.detach()))
    assert set(parts) == {
        "total",
        "viability",
        "horizon",
        "take_profit",
        "stop_loss",
        "future_max",
        "net",
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"temporal_pooling": "mean", "recurrent_layers": 1},
        {"temporal_pooling": "attention", "hidden_size": 32},
        {"bidirectional": True, "recurrent_layers": 1},
        {"separate_timeframe_encoders": True, "recurrent_layers": 1},
        {"timeframe_fusion": "concat", "residual_connection": True},
    ],
)
def test_gru_refinement_variants_preserve_contract(overrides: dict[str, object]) -> None:
    model = MultiTimeframeSequenceModel(
        SequenceModelConfig(architecture="gru", **overrides),  # type: ignore[arg-type]
        symbol_count=3,
    )
    outputs = model(torch.randn(2, 6, 5, 14), torch.tensor([0, 1]))
    assert outputs["viability_logit"].shape == (2,)
    assert outputs["timeframe_weights"].shape == (2, 6)
    assert torch.isfinite(outputs["net"]).all()

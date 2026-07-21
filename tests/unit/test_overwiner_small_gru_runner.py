from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from quantbot.ml.overwiner_architecture_screen import CANONICAL_ACTION_COORDINATES
from quantbot.ml.overwiner_small_gru import SmallGRUConfig, SmallGRUExpectedNet
from scripts import screen_overwiner_small_gru as runner

CONFIG_PATH = Path("config/overwiner-small-gru-screen.research.yaml")


def _data(rows: int = 256) -> runner.base.ScreenData:
    return runner.base.ScreenData(
        features=np.zeros((rows, 10, 44), dtype=np.float32),
        timestamps=np.arange(rows, dtype=np.int64) * runner.base.ONE_MINUTE_NS,
        availability=np.ones((rows, 10), dtype=bool),
        open_prices=np.full((rows, 10), 100.0, dtype=np.float32),
        close_prices=np.full((rows, 10), 101.0, dtype=np.float32),
        target_valid=np.ones((rows, 10), dtype=bool),
        symbols=tuple(f"PAIR{pair}" for pair in range(10)),
        feature_names=tuple(f"feature_{index}" for index in range(44)),
        coordinates=CANONICAL_ACTION_COORDINATES,
    )


def test_config_is_exactly_posthoc_small_and_plan0050_comparable() -> None:
    config = runner._load_config(CONFIG_PATH)

    assert config["mode"] == "research_only_no_orders"
    assert config["post_hoc"] == {
        "selected_after_plan0050_results": True,
        "exploratory_only": True,
        "confirmation_required_for_any_positive_diagnostic": True,
        "comparison_reference": "Plan0050",
    }
    assert config["small_gru"] == {
        "pair_embedding_size": 4,
        "hidden_size": 32,
        "context_size": 32,
        "recurrent_layers": 1,
        "factor_rank": 16,
        "expected_parameter_count": 13_696,
        "parameter_cap_exclusive": 25_000,
    }
    assert config["safety"]["trade_authorized"] is False
    assert config["safety"]["default_action"] == "NO_TRADE"


def test_config_fails_closed_if_posthoc_or_shared_contract_changes(
    tmp_path: Path,
) -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["post_hoc"]["exploratory_only"] = False
    changed_post_hoc = tmp_path / "changed-post-hoc.yaml"
    changed_post_hoc.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="post-hoc contract"):
        runner._load_config(changed_post_hoc)

    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["data"]["base_round_trip_cost_bps"] = 20.0
    changed_fee = tmp_path / "changed-fee.yaml"
    changed_fee.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="common contract"):
        runner._load_config(changed_fee)


def test_terminal_status_never_claims_promotion_or_trade_authority() -> None:
    assert (
        runner._terminal_status(smoke=True, diagnostic_passed=True)
        == "SMOKE_COMPLETED_NO_INTERPRETATION"
    )
    assert (
        runner._terminal_status(smoke=False, diagnostic_passed=False)
        == "EXPLORATORY_SMALL_GRU_REJECTED"
    )
    assert (
        runner._terminal_status(smoke=False, diagnostic_passed=True)
        == "EXPLORATORY_SMALL_GRU_SIGNAL_REQUIRES_PREDECLARED_CONFIRMATION"
    )


def test_checkpoint_replays_strictly_and_rejects_missing_state(tmp_path: Path) -> None:
    data = _data()
    config = SmallGRUConfig(context_dropout=0.0)
    model = SmallGRUExpectedNet(config, data.coordinates)
    payload = {
        "state_dict": model.state_dict(),
        "scaler_median": torch.zeros(10, 44),
        "scaler_scale": torch.ones(10, 44),
    }
    good = tmp_path / "good.pt"
    torch.save(payload, good)

    runner._strict_checkpoint_replay(good, config=config, data=data)

    state = dict(model.state_dict())
    state.pop("gru.weight_ih_l0")
    bad = tmp_path / "bad.pt"
    torch.save({**payload, "state_dict": state}, bad)
    with pytest.raises(RuntimeError, match="Missing key"):
        runner._strict_checkpoint_replay(bad, config=config, data=data)


def test_coordinate_hash_and_model_contract_are_deterministic() -> None:
    data = _data()
    config = runner._load_config(CONFIG_PATH)
    model_config = runner._model_config(config)
    model = SmallGRUExpectedNet(model_config, data.coordinates)

    assert runner._coordinate_hash(data) == runner._coordinate_hash(data)
    assert model.metadata()["trainable_parameters"] == runner.EXPECTED_PARAMETER_COUNT
    assert model.metadata()["hidden_size"] == 32

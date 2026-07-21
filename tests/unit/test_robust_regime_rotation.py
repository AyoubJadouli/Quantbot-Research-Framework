from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbot.research import robust_regime_rotation as rotation_core
from quantbot.research.published_strategy_comparison import SYMBOLS, DailyPanel
from quantbot.research.robust_regime_rotation import (
    GuardedRotationSpec,
    artifact_manifest_sha256,
    build_campaign_summary,
    build_rotation_strategies,
    evaluate_rotation_strategies,
    write_rotation_artifacts,
)

VALIDATION_START = pd.Timestamp("2021-01-01", tz="UTC")
VALIDATION_END = pd.Timestamp("2021-07-01", tz="UTC")


def _panel(
    *,
    start: str = "2019-01-01",
    end: str = "2022-01-01",
    direction: float = 1.0,
    tied_symbols: bool = False,
) -> DailyPanel:
    timestamps = pd.date_range(start, end, freq="D", tz="UTC")
    days = np.arange(len(timestamps), dtype=np.float64)[:, None]
    if tied_symbols:
        daily_log_drift = np.full((1, len(SYMBOLS)), 0.0008, dtype=np.float64)
    else:
        daily_log_drift = np.linspace(0.0002, 0.0011, len(SYMBOLS), dtype=np.float64)[None, :]
    close = 100.0 * np.exp(direction * days * daily_log_drift)
    open_price = np.vstack([close[0], close[:-1]])
    high = np.maximum(open_price, close) * 1.001
    low = np.minimum(open_price, close) * 0.999
    quote_volume = np.broadcast_to(
        np.linspace(1_000_000.0, 2_000_000.0, len(SYMBOLS), dtype=np.float64),
        close.shape,
    ).copy()
    return DailyPanel(
        timestamps=timestamps,
        symbols=SYMBOLS,
        open=open_price,
        high=high,
        low=low,
        close=close,
        quote_volume=quote_volume,
    )


def _spec(
    *,
    bootstrap_samples: int = 96,
    bootstrap_seed: int = 20260705,
) -> GuardedRotationSpec:
    return GuardedRotationSpec(
        formation_days_values=(30, 60),
        top_k_values=(1, 2),
        market_threshold_bps_values=(0.0,),
        min_selected_formation_bps_values=(0.0,),
        calibration_windows=3,
        required_history_days=120,
        min_calibration_trades=1,
        bootstrap_samples=bootstrap_samples,
        bootstrap_block_months=2,
        bootstrap_seed=bootstrap_seed,
    )


def _location(panel: DailyPanel, value: str | pd.Timestamp) -> int:
    timestamp = pd.Timestamp(value)
    timestamp = (
        timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
    )
    matches = np.flatnonzero(panel.timestamps == timestamp)
    assert len(matches) == 1
    return int(matches[0])


def test_future_mutation_cannot_change_an_earlier_rotation_decision() -> None:
    panel = _panel()
    spec = _spec()
    baseline = build_rotation_strategies(
        panel,
        validation_start=VALIDATION_START,
        validation_end=pd.Timestamp("2022-01-01", tz="UTC"),
        spec=spec,
    )

    mutation_start = pd.Timestamp("2021-07-16", tz="UTC")
    mutation_index = _location(panel, mutation_start)
    changed_arrays: dict[str, np.ndarray] = {}
    for field in ("open", "high", "low", "close", "quote_volume"):
        values = np.asarray(getattr(panel, field), dtype=np.float64).copy()
        values[mutation_index:] *= 7.0
        changed_arrays[field] = values
    mutated = replace(
        panel,
        open=changed_arrays["open"],
        high=changed_arrays["high"],
        low=changed_arrays["low"],
        close=changed_arrays["close"],
        quote_volume=changed_arrays["quote_volume"],
    )
    changed = build_rotation_strategies(
        mutated,
        validation_start=VALIDATION_START,
        validation_end=pd.Timestamp("2022-01-01", tz="UTC"),
        spec=spec,
    )

    for strategy_id, strategy in baseline.strategies.items():
        np.testing.assert_array_equal(
            strategy.weights[:mutation_index],
            changed.strategies[strategy_id].weights[:mutation_index],
        )
        if "max_input_time" not in strategy.decisions:
            continue
        mask = pd.to_datetime(strategy.decisions["max_input_time"], utc=True) < mutation_start
        pd.testing.assert_frame_equal(
            strategy.decisions.loc[mask].reset_index(drop=True),
            changed.strategies[strategy_id].decisions.loc[mask].reset_index(drop=True),
        )


def test_signal_and_closed_calibration_precede_next_open_execution() -> None:
    panel = _panel()
    built = build_rotation_strategies(
        panel,
        validation_start=VALIDATION_START,
        validation_end=VALIDATION_END,
        spec=_spec(),
    )
    baseline = built.strategies["guard12_baseline"]
    decisions = baseline.decisions

    signal = pd.to_datetime(decisions["signal_time"], utc=True)
    maximum_input = pd.to_datetime(decisions["max_input_time"], utc=True)
    calibration_last = pd.to_datetime(decisions["calibration_last_known_time"], utc=True)
    execution = pd.to_datetime(decisions["execution_time"], utc=True)
    hold_end = pd.to_datetime(decisions["hold_end"], utc=True)
    assert (signal == maximum_input).all()
    assert (signal < execution).all()
    assert (calibration_last < execution).all()
    assert (execution < hold_end).all()

    first = decisions.iloc[0]
    signal_index = _location(panel, first["signal_time"])
    execution_index = _location(panel, first["execution_time"])
    assert execution_index == signal_index + 1
    assert baseline.weights[signal_index].sum() == pytest.approx(0.0)
    assert baseline.weights[execution_index].sum() > 0.0


def test_negative_market_gate_fails_to_cash_for_all_rotation_arms() -> None:
    panel = _panel(direction=-1.0)
    built = build_rotation_strategies(
        panel,
        validation_start=VALIDATION_START,
        validation_end=VALIDATION_END,
        spec=_spec(),
    )
    start = _location(panel, VALIDATION_START)
    end = _location(panel, VALIDATION_END)

    for strategy_id in ("guard12_baseline", "guard12_cap2", "fixed60_top1"):
        assert not built.strategies[strategy_id].weights[start:end].any()
    assert built.candidate_months["chosen_family"].eq("no_trade").all()
    assert built.candidate_months["baseline_selected_symbol"].eq("NO_TRADE").all()
    assert built.candidate_months["challenger_selected_symbol"].eq("NO_TRADE").all()


def test_challenger_targets_are_long_only_and_never_exceed_half_capital() -> None:
    panel = _panel(tied_symbols=True)
    built = build_rotation_strategies(
        panel,
        validation_start=VALIDATION_START,
        validation_end=VALIDATION_END,
        spec=_spec(),
    )
    start = _location(panel, VALIDATION_START)
    end = _location(panel, VALIDATION_END)
    challenger = built.strategies["guard12_cap2"]
    targets = challenger.weights[start:end]

    assert np.isfinite(targets).all()
    assert targets.min() >= 0.0
    assert targets.max() == pytest.approx(0.5)
    assert np.max(targets.sum(axis=1)) <= 1.0 + 1e-12
    assert challenger.decisions["maximum_pair_weight"].max() == pytest.approx(0.5)
    assert challenger.decisions["target_exposure"].eq(1.0).all()


def test_challenger_leaves_half_in_cash_when_only_one_symbol_is_eligible() -> None:
    returns = np.full(len(SYMBOLS), -0.02, dtype=np.float64)
    returns[3] = 0.04
    snapshot = rotation_core._MonthlySnapshot(
        execution_index=10,
        signal_index=9,
        next_execution_index=20,
        eligible=np.ones(len(SYMBOLS), dtype=np.bool_),
        returns_by_horizon={30: returns},
        known_hold_returns=np.zeros(len(SYMBOLS), dtype=np.float64),
    )
    params = rotation_core.PolicyParameters(30, 1, -500.0, 100.0)
    baseline = np.zeros(len(SYMBOLS), dtype=np.float64)
    baseline[3] = 1.0

    challenger = rotation_core._challenger_weights(
        snapshot,
        params,
        baseline,
        _spec(),
    )

    assert challenger[3] == pytest.approx(0.5)
    assert challenger.sum() == pytest.approx(0.5)
    assert np.count_nonzero(challenger) == 1


def test_tied_policy_and_symbol_selection_is_deterministic() -> None:
    panel = _panel(tied_symbols=True)
    spec = _spec()
    first = build_rotation_strategies(
        panel,
        validation_start=VALIDATION_START,
        validation_end=VALIDATION_END,
        spec=spec,
    )
    second = build_rotation_strategies(
        panel,
        validation_start=VALIDATION_START,
        validation_end=VALIDATION_END,
        spec=spec,
    )

    pd.testing.assert_frame_equal(first.candidate_months, second.candidate_months)
    for strategy_id, strategy in first.strategies.items():
        np.testing.assert_array_equal(
            strategy.weights,
            second.strategies[strategy_id].weights,
        )
        pd.testing.assert_frame_equal(
            strategy.decisions,
            second.strategies[strategy_id].decisions,
        )
        assert strategy.metadata == second.strategies[strategy_id].metadata

    assert first.candidate_months["chosen_formation_days"].eq(30).all()
    # With tied returns the frozen concentration penalty deterministically favors
    # top-two over the concentrated top-one candidate.
    assert first.candidate_months["chosen_top_k"].eq(2).all()
    assert first.candidate_months["baseline_selected_symbol"].eq(f"{SYMBOLS[0]},{SYMBOLS[1]}").all()
    assert (
        first.candidate_months["challenger_selected_symbol"].eq(f"{SYMBOLS[0]},{SYMBOLS[1]}").all()
    )


def test_cost_scenarios_reconcile_terminal_fees_and_end_flat() -> None:
    panel = _panel()
    spec = _spec()
    _, comparison = evaluate_rotation_strategies(
        panel,
        validation_start=VALIDATION_START,
        validation_end=VALIDATION_END,
        spec=spec,
    )
    assert tuple(comparison.scenarios) == (21.0, 31.0, 51.0)

    endings: list[float] = []
    for cost, results in comparison.scenarios.items():
        result = results["guard12_cap2"]
        terminal = result.daily.iloc[-1]
        weight_columns = [column for column in result.daily if column.startswith("weight_")]
        assert bool(terminal["terminal_liquidation"])
        assert terminal["exposure"] == pytest.approx(0.0)
        assert terminal[weight_columns].to_numpy(dtype=float).sum() == pytest.approx(0.0)
        assert terminal["turnover"] > 0.0
        assert terminal["fee_bps"] == pytest.approx(cost / 2.0 * terminal["turnover"])
        assert result.daily["fee_bps"].sum() == pytest.approx(
            cost / 2.0 * result.daily["turnover"].sum()
        )
        assert result.summary["fee_drag_bps"] == pytest.approx(result.daily["fee_bps"].sum())
        endings.append(float(result.summary["ending_equity"]))
    assert endings[0] > endings[1] > endings[2]

    summary, monthly = build_campaign_summary(
        comparison,
        starting_equity=100.0,
        spec=spec,
    )
    assert summary["operational_action"] == "NO_TRADE"
    for cost, results in comparison.scenarios.items():
        for strategy_id, result in results.items():
            rows = monthly.loc[
                monthly["strategy_id"].eq(strategy_id) & monthly["round_trip_cost_bps"].eq(cost),
                "net_return_bps",
            ].to_numpy(dtype=float)
            compounded_equity = 100.0 * float(np.prod(1.0 + rows / 10_000.0))
            assert compounded_equity == pytest.approx(
                float(result.summary["ending_equity"]),
                rel=1e-12,
                abs=1e-12,
            )

    with pytest.raises(ValueError, match="requires cost scenarios"):
        evaluate_rotation_strategies(
            panel,
            validation_start=VALIDATION_START,
            validation_end=VALIDATION_END,
            costs=(31.0,),
            spec=spec,
        )


def test_moving_block_bootstrap_and_campaign_summary_are_deterministic() -> None:
    panel = _panel()
    spec = _spec(bootstrap_samples=128, bootstrap_seed=73)
    _, comparison = evaluate_rotation_strategies(
        panel,
        validation_start=VALIDATION_START,
        validation_end=VALIDATION_END,
        spec=spec,
    )

    first_summary, first_monthly = build_campaign_summary(
        comparison,
        starting_equity=100.0,
        spec=spec,
    )
    second_summary, second_monthly = build_campaign_summary(
        comparison,
        starting_equity=100.0,
        spec=spec,
    )
    assert first_summary["paired_log_return"] == second_summary["paired_log_return"]
    pd.testing.assert_frame_equal(first_monthly, second_monthly)

    differences = np.asarray([0.01, -0.02, 0.03, 0.005, -0.004], dtype=np.float64)
    first = rotation_core._moving_block_lower_bound(
        differences,
        samples=128,
        block_months=2,
        seed=73,
    )
    second = rotation_core._moving_block_lower_bound(
        differences,
        samples=128,
        block_months=2,
        seed=73,
    )
    assert first == second


def test_artifact_manifest_hashes_every_written_artifact(tmp_path: Path) -> None:
    panel = _panel()
    spec = _spec(bootstrap_samples=32)
    built, comparison = evaluate_rotation_strategies(
        panel,
        validation_start=VALIDATION_START,
        validation_end=VALIDATION_END,
        spec=spec,
    )
    root = tmp_path / "campaign"
    written = write_rotation_artifacts(
        root,
        built=built,
        comparison=comparison,
        spec=spec,
        starting_equity=100.0,
        provenance={"source": "unit-test", "consumed_evidence": True},
        frozen_config={"campaign_id": "unit-test-locked-v1"},
    )

    manifest_path = Path(written["paths"]["artifact_hashes"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_paths = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and path.name != manifest_path.name
    }
    assert set(manifest) == expected_paths
    assert manifest == written["artifact_hashes"]
    for relative, digest in manifest.items():
        assert digest == sha256((root / relative).read_bytes()).hexdigest()
    assert artifact_manifest_sha256(manifest_path) == sha256(manifest_path.read_bytes()).hexdigest()

    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["operational_action"] == "NO_TRADE"
    assert summary["promotion_eligible"] is False
    assert summary["consumed_evidence"] is True
    assert (root / "provenance.json").is_file()
    assert (root / "frozen-config.json").is_file()

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from scripts import train_overwiner_action_utility as runner


def _config() -> dict[str, object]:
    return {
        "expected_policy": {
            "primary_cadence_target_per_day": 1.5,
            "additional_friction_bps": 10.0,
        },
        "expected_model_selection": {
            "final_policy_december_global_mse_veto": False,
            "final_policy_december_paired_day_veto": False,
            "final_policy_january_global_mse_veto": False,
            "final_policy_stressed_mean_bootstrap_veto": False,
        },
        "gates": {
            "minimum_january_trades": 30,
            "minimum_contributing_symbols": 4,
            "minimum_distinct_actions": 3,
            "maximum_symbol_share": 0.40,
            "maximum_action_share": 0.40,
            "maximum_drawdown_bps": 500.0,
        },
    }


def _passing_replay() -> dict[str, object]:
    return {
        "trades_per_utc_day": 1.5,
        "active_day_fraction": 0.70,
        "trade_count": 35,
        "contributing_symbol_count": 5,
        "distinct_action_count": 4,
        "maximum_symbol_trade_share": 0.35,
        "maximum_action_trade_share": 0.35,
        "invalid_execution_abstentions": 0,
        "stresses": [
            {
                "extra_round_trip_bps": 10.0,
                "compounded_return_bps": 25.0,
                "maximum_drawdown_bps": 100.0,
            }
        ],
    }


def test_selection_aware_final_gate_keeps_legacy_scores_and_bootstrap_diagnostic() -> None:
    unfavorable_diagnostics = {
        "legacy_december_global_mse_improved": False,
        "legacy_december_paired_day_mse_interval": {"upper_delta_bps2": 99.0},
        "january_global_mse_improved": False,
        "declared_as_veto": False,
    }
    unfavorable_bootstrap = {"lower_mean_bps": -50.0, "upper_mean_bps": 10.0}

    result = runner._expected_gate(
        _passing_replay(),
        calibration_target=1.5,
        december_model_gate_passed=True,
        non_veto_model_diagnostics=unfavorable_diagnostics,
        q10_coverage=0.95,
        stressed_bootstrap=unfavorable_bootstrap,
        config=_config(),
    )

    assert result["passed"] is True
    assert result["reasons"] == []
    assert result["non_veto_model_diagnostics"] == unfavorable_diagnostics
    assert result["non_veto_stressed_mean_bootstrap"] == unfavorable_bootstrap

    blocked = runner._expected_gate(
        _passing_replay(),
        calibration_target=1.5,
        december_model_gate_passed=False,
        non_veto_model_diagnostics=unfavorable_diagnostics,
        q10_coverage=0.95,
        stressed_bootstrap=unfavorable_bootstrap,
        config=_config(),
    )
    assert blocked["passed"] is False
    assert blocked["reasons"] == ["declared_december_model_gate_failed"]


def test_selection_aware_final_gate_rejects_reenabling_undeclared_veto() -> None:
    config = deepcopy(_config())
    model_selection = config["expected_model_selection"]
    assert isinstance(model_selection, dict)
    model_selection["final_policy_january_global_mse_veto"] = True

    with pytest.raises(ValueError, match="requires .*false"):
        runner._expected_gate(
            _passing_replay(),
            calibration_target=1.5,
            december_model_gate_passed=True,
            non_veto_model_diagnostics={},
            q10_coverage=0.95,
            stressed_bootstrap={"lower_mean_bps": 1.0},
            config=config,
        )


def test_stressed_bootstrap_diagnostic_fails_soft_for_degenerate_days() -> None:
    day_ns = 1440 * runner.ONE_MINUTE_NS
    result = runner._expected_stressed_bootstrap(
        {
            "trades": [
                {
                    "signal_time_ns": 0,
                    "realized_net_bps": 20.0,
                }
            ]
        },
        np.arange(31, dtype=np.int64) * day_ns,
        extra_friction_bps=10.0,
        resamples=1000,
        confidence_level=0.95,
        seed=20260751,
    )

    assert result is not None
    assert result["available"] is False
    assert "empty UTC-day bootstrap" in str(result["reason"])

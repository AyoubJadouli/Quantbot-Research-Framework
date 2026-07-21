from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import generate_low_anchor_inverse_plot as plotter
from scripts import generate_low_anchor_momentum_plot as base_plotter


def _compounded(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.expm1(np.log1p(array / 10_000.0).sum()) * 10_000.0)


def _synthetic_inverse_run(root: Path) -> None:
    root.mkdir(parents=True)
    profiles: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []
    monthly: list[dict[str, object]] = []
    reasons = (
        "fixed_target_open",
        "fixed_target_touch",
        "dynamic_trail_touch",
        "timeout_3m",
        "timeout_180m",
    )
    start = int(np.datetime64("2025-04-01T00:00:00", "ns").astype(np.int64))
    for profile_index, name in enumerate(base_plotter.PROFILE_NAMES):
        net = [-12.0 - profile_index, 4.0 - profile_index]
        stressed = [value - 10.0 for value in net]
        profiles.append(
            {
                "profile": {"name": name},
                "attempt_count": 4,
                "filled_attempts": 2,
                "fill_rate": 0.5,
                "base_performance": {
                    "compounded_return_bps": _compounded(net),
                },
                "stressed_performance": {
                    "compounded_return_bps": _compounded(stressed),
                },
            }
        )
        for trade_index, (base_net, stress_net) in enumerate(zip(net, stressed, strict=True)):
            trades.append(
                {
                    "profile_name": name,
                    "attempt_index": trade_index,
                    "exit_index": trade_index,
                    "exit_bar_open_time_ns": (
                        start + (profile_index * 2 + trade_index) * 86_400_000_000_000
                    ),
                    "exit_reason": reasons[profile_index],
                    "net_return_bps": base_net,
                    "stressed_net_return_bps": stress_net,
                }
            )
        for month in base_plotter.MONTHS:
            monthly.append(
                {
                    "profile_name": name,
                    "period_id": month,
                    "trades": 2,
                    "stressed_compounded_return_bps": -25.0 - profile_index,
                }
            )
    summary = {
        "status": plotter.EXPECTED_STATUS,
        "strategy_kind": "spot_safe_long_only_inverse_weakness",
        "selector": plotter.EXPECTED_SELECTOR,
        "ranking_transform": plotter.EXPECTED_RANKING_TRANSFORM,
        "operational_action": "NO_TRADE",
        "short_selling_allowed": False,
        "smoke": False,
        "evidence_eligible": True,
        "profiles": profiles,
    }
    (root / "summary.json").write_text(
        json.dumps(summary, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(trades).to_csv(root / "trades.csv", index=False)
    pd.DataFrame(monthly).to_csv(root / "monthly.csv", index=False)


def test_generate_inverse_plot_is_nonempty_and_no_trade_labeled(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    output = tmp_path / "inverse.png"
    _synthetic_inverse_run(run)

    result = plotter.generate_plot(run, output)

    assert result["status"] == ("DESCRIPTIVE_LONG_ONLY_INVERSE_OHLC_PROXY_NO_TRADE_PLOT")
    assert len(str(result["output_sha256"])) == 64
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output.stat().st_size > 10_000


@pytest.mark.parametrize(
    ("key", "value", "match"),
    (
        ("short_selling_allowed", True, "long-only NO_TRADE boundary"),
        ("selector", "maximum_actual_return", "selector identity"),
    ),
)
def test_inverse_plot_rejects_unsafe_or_wrong_identity(
    tmp_path: Path,
    key: str,
    value: object,
    match: str,
) -> None:
    run = tmp_path / "run"
    _synthetic_inverse_run(run)
    path = run / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary[key] = value
    path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        plotter._load_inputs(run)

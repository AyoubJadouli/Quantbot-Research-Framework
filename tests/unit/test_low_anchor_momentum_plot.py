from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import generate_low_anchor_momentum_plot as plotter


def _compounded(values: list[float]) -> float:
    return float(np.expm1(np.log1p(np.asarray(values) / 10_000.0).sum()) * 10_000.0)


def _synthetic_run(root: Path) -> None:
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
    for profile_index, name in enumerate(plotter.PROFILE_NAMES):
        base = [-10.0 - profile_index, 5.0 - profile_index]
        stressed = [value - 10.0 for value in base]
        profiles.append(
            {
                "profile": {"name": name},
                "attempt_count": 4,
                "filled_attempts": 2,
                "fill_rate": 0.5,
                "base_performance": {
                    "compounded_return_bps": _compounded(base),
                },
                "stressed_performance": {
                    "compounded_return_bps": _compounded(stressed),
                },
            }
        )
        for trade_index, (net, stressed_net) in enumerate(zip(base, stressed, strict=True)):
            trades.append(
                {
                    "profile_name": name,
                    "attempt_index": trade_index,
                    "exit_index": trade_index,
                    "exit_bar_open_time_ns": (
                        start + (profile_index * 2 + trade_index) * 86_400_000_000_000
                    ),
                    "exit_reason": reasons[profile_index],
                    "net_return_bps": net,
                    "stressed_net_return_bps": stressed_net,
                }
            )
        for month in plotter.MONTHS:
            monthly.append(
                {
                    "profile_name": name,
                    "period_id": month,
                    "trades": 2,
                    "stressed_compounded_return_bps": -20.0 - profile_index,
                }
            )
    summary = {
        "status": "NO_SUPPORTED_LOW_ANCHOR_MOMENTUM_PROFILE",
        "operational_action": "NO_TRADE",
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


def test_generate_plot_is_nonempty_hash_guarded_and_safety_labeled(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    output = tmp_path / "plot.png"
    _synthetic_run(run)

    result = plotter.generate_plot(run, output)

    assert result["status"] == "DESCRIPTIVE_OHLC_PROXY_NO_TRADE_PLOT"
    assert len(str(result["output_sha256"])) == 64
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output.stat().st_size > 10_000


def test_plot_rejects_summary_without_no_trade_boundary(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _synthetic_run(run)
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["operational_action"] = "TRADE"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="NO_TRADE safety boundary"):
        plotter._load_inputs(run)

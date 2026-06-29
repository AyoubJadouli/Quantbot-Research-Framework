# ExecPlan 0020: Regime Rotation Exit Overlay

Status: evidence complete, research-only

Date: 2026-06-28

## Goal

Test whether monthly regime-rotation entries can be improved with intra-month stop/target exits while preserving the causal entry selector.

## Constraints

- Research and paper backtesting only.
- Entry rows must come from already-causal monthly selectors.
- Fixed overlay grids are diagnostics only unless the exit parameters are chosen causally.
- Same-candle stop/target ambiguity is counted conservatively as stop first.
- Fees are deducted from every traded-month return.

## Scripts

- Fixed diagnostic grid: `scripts/test_regime_rotation_exit_overlay.py`
- Causal stop/target selector: `scripts/test_regime_rotation_causal_exit_overlay.py`

Verification:

```bash
.venv/bin/python -m py_compile scripts/test_regime_rotation_exit_overlay.py scripts/test_regime_rotation_causal_exit_overlay.py
```

## Fixed Grid Results

The fixed grid tested stop values `0,1500,2500,3500,5000` bps and target values `0,3000,5000,8000,12000` bps. Take-profit caps generally hurt because they cut off monthly trend winners.

| Dataset | Best fixed overlay | Final cash from 100 USDT | Compounded return | Max drawdown | Artifact |
|---|---|---:|---:|---:|---|
| 5y guarded selector | 2500 bps stop, no target | 504.73 USDT | +40473.14 bps | -2955.10 bps | `labs/results/regime_rotation_exit_overlay_20260628/vol5y_guard12_grid_v1/summary.json` |
| 5y guarded selector, 80 bps fee | 2500 bps stop, no target | 463.45 USDT | +36345.12 bps | -3056.13 bps | `labs/results/regime_rotation_exit_overlay_20260628/vol5y_guard12_grid_fee80_v1/summary.json` |
| 27m/15m guarded selector | 1500 bps stop, no target | 946.17 USDT | +84616.56 bps | -1520.00 bps | `labs/results/regime_rotation_exit_overlay_20260628/top27m15m_guard12_grid_v1/summary.json` |
| 27m/15m guarded selector, 80 bps fee | 1500 bps stop, no target | 891.52 USDT | +79152.45 bps | -1580.00 bps | `labs/results/regime_rotation_exit_overlay_20260628/top27m15m_guard12_grid_fee80_v1/summary.json` |

Interpretation: stops are promising, but the best stop differs by dataset. Choosing the best fixed stop from the full validation grid is not promotable.

## Causal Exit Selection Results

The causal selector chooses stop/target settings using prior selected monthly windows only. It was tested with stop values `0,1500,2500,3500,5000` and no take-profit cap.

| Dataset/test | Post-warmup windows | Causal exit final cash | Same-window no-overlay cash | Same-window best fixed stop cash | Decision |
|---|---:|---:|---:|---:|---|
| 5y exit calibration 6 | 39 | 353.00 USDT | 408.43 USDT | 489.57 USDT at 2500 bps stop | Rejected |
| 5y exit calibration 12 | 33 | 428.32 USDT | 400.13 USDT | 479.61 USDT at 2500 bps stop | Improves no-overlay but lags fixed diagnostic |
| 27m/15m exit calibration 6 | 12 | 694.02 USDT | 978.42 USDT | 978.42 USDT with no overlay | Rejected |

Artifacts:

- `labs/results/regime_rotation_causal_exit_overlay_20260628/vol5y_guard12_exitcal6_v1/summary.json`
- `labs/results/regime_rotation_causal_exit_overlay_20260628/vol5y_guard12_exitcal12_v1/summary.json`
- `labs/results/regime_rotation_causal_exit_overlay_20260628/top27m15m_guard12_exitcal6_v1/summary.json`

## Decision

Do not promote an exit overlay yet. Fixed stops are a useful diagnostic and reduce drawdown, especially the 2500 bps stop on 5y and 1500 bps stop on 27m/15m, but causal stop selection is not robust across datasets. The next exit research should use a simpler pre-registered universal stop rule or a longer calibration history before allowing stop-size switching.

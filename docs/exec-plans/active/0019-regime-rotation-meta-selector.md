# ExecPlan 0019: Regime Rotation Meta-Selector

Status: evidence complete, research-only

Date: 2026-06-28

## Goal

Create and test a causal monthly regime-rotation meta-selector that can choose between simple single-winner momentum, generalized top-k momentum, top-k risk mode, and no-trade before each unseen monthly validation window.

## Context

The generalized monthly rotation selector improved the five-year high-volume universe but did not beat the simpler selector on the shorter 27-month 15m dataset. The next test must decide whether a meta-selector can keep the useful long-history improvement while avoiding overfitting on shorter histories.

## Constraints

- Research and paper backtesting only.
- Spot-only rows; no leverage, shorts, broker-native orders, or mainnet order path.
- Parameter and family choices must use prior monthly windows only.
- Fees must be included in traded-month returns.
- Negative results must be documented.

## Checklist

- [x] Add a reproducible meta-selector script.
- [x] Verify the script compiles.
- [x] Test on the five-year high-volume 5m dataset.
- [x] Test on the 27-month 15m dataset.
- [x] Stress fees where useful.
- [x] Update strategy experience memory and research notes.
- [x] Decide whether the meta-selector improves the current rotation baseline.

## Results

Unguarded meta-selection failed on the 27-month 15m dataset: it selected complex families with only 6 months of calibration and fell to 420.38 USDT from 100, worse than both the generalized and simple baselines.

A guarded version was then added to `scripts/test_regime_rotation_meta_selector.py`: complex families (`generalized`, `topk_risk`) are disabled unless `calibration_windows >= 12`.

| Dataset/test | Windows | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Fee | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| 5y volume, cal12 guarded | 45 | 15 | 9 / 6 | 451.46 USDT | +35145.86 bps | 20 bps | `labs/results/regime_rotation_meta_selector_20260628/vol5y_cal12_guard12_v1/summary.json` |
| 5y volume, cal12 guarded fee stress | 45 | 15 | 9 / 6 | 413.98 USDT | +31398.04 bps | 80 bps | `labs/results/regime_rotation_meta_selector_20260628/vol5y_cal12_guard12_fee80_v1/summary.json` |
| 27m/15m, cal6 guarded | 18 | 11 | 7 / 4 | 941.32 USDT | +84132.32 bps | 20 bps | `labs/results/regime_rotation_meta_selector_20260628/top27m15m_cal6_guard12_v1/summary.json` |
| 27m/15m, cal6 guarded fee stress | 18 | 11 | 7 / 4 | 886.43 USDT | +78643.37 bps | 80 bps | `labs/results/regime_rotation_meta_selector_20260628/top27m15m_cal6_guard12_fee80_v1/summary.json` |
| 27m/15m, cal9 guarded | 15 | 8 | 5 / 3 | 767.97 USDT | +66797.44 bps | 20 bps | `labs/results/regime_rotation_meta_selector_20260628/top27m15m_cal9_guard12_v1/summary.json` |

Decision: the guarded meta-selector is a safer selector than the unguarded version because it keeps the 5-year generalized result and falls back to the simple winner on short-history tests. It does not create a new higher return than the best per-dataset baseline, so it is a selector policy, not a promoted strategy.

## Stability-Edge Follow-Up

The script was extended with `--complex-family-min-edge-bps`, requiring complex families to beat the best simple-family calibration score by a margin before they are eligible. This was tested as a softer alternative to the hard `calibration_windows >= 12` guard.

| Dataset/test | Edge | Final cash from 100 USDT | Compounded return | Family behavior | Artifact |
|---|---:|---:|---:|---|---|
| 5y volume cal12 | 1000 bps | 375.31 USDT | +27531.26 bps | Preserved some complex choices but hurt the 5y winner | `labs/results/regime_rotation_meta_selector_20260628/vol5y_cal12_edge1000_v1/summary.json` |
| 5y volume cal12 | 2000 bps | 337.90 USDT | +23790.25 bps | Too conservative for 5y | `labs/results/regime_rotation_meta_selector_20260628/vol5y_cal12_edge2000_v1/summary.json` |
| 27m/15m cal6 | 1000 bps | 420.38 USDT | +32037.78 bps | Still allowed bad complex switches | `labs/results/regime_rotation_meta_selector_20260628/top27m15m_cal6_edge1000_v1/summary.json` |
| 27m/15m cal6 | 2000 bps | 941.32 USDT | +84132.32 bps | Fell back to simple winner | `labs/results/regime_rotation_meta_selector_20260628/top27m15m_cal6_edge2000_v1/summary.json` |

Decision: the edge gate is inferior to the hard 12-month complexity guard. A high enough edge protects the short dataset but sacrifices too much of the 5y result.

## Acceptance Criteria

- Results include final cash, compounded return, wins/losses, trade count, max drawdown, selected family counts, and artifact links.
- The selector never uses the current validation month to choose the policy family or parameters.
- The conclusion states whether the meta-selector beats both simple and generalized baselines on each tested dataset.

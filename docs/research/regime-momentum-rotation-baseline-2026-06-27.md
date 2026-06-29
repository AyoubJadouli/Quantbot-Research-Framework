# Regime Momentum Rotation Baseline

Status: positive research baseline, not promoted

Date: 2026-06-27

## Summary

After the fixed `market-breadth-blacklist` intraday policy failed backward validation, a simpler regime-rotation baseline was tested. The idea came from momentum and dynamic trend-following research: use recent market state to decide whether to trade, then select the prior-period winner.

The best tested rule is monthly and spot-only:

- If the prior 30-day equal-weight market return is positive, buy the best prior-30-day symbol for the next monthly window.
- If the prior 30-day equal-weight market return is not positive, hold no position.
- Apply a 20 bps roundtrip fee to each traded month.
- Use only symbols with broad two-year coverage to avoid listing-artifact winners.

This is not a live-trading strategy. It is a research baseline that needs stronger out-of-sample validation, but it is the first continuation test that produced a positive multi-window result after fees.

## Internet Research Ideas Used

- Time-series momentum literature supports using past returns as trading signals, while warning that lookback importance can change over time.
- Dynamic momentum research argues for adapting to changing relationships between past and future returns rather than assuming one fixed rule.
- Behavioral/reversal literature motivated testing loser-reversal too, but the monthly reversal baseline failed here.

## Artifacts

- Script: `scripts/test_regime_rotation_baselines.py`
- Summary: `labs/results/regime_rotation_baselines_20260627/monthly_v1/summary.json`
- Momentum rows: `labs/results/regime_rotation_baselines_20260627/monthly_v1/monthly_regime_momentum.csv`
- Momentum equity: `labs/results/regime_rotation_baselines_20260627/monthly_v1/monthly_regime_momentum_equity.csv`
- Reversal rows: `labs/results/regime_rotation_baselines_20260627/monthly_v1/monthly_regime_reversal.csv`
- Reversal equity: `labs/results/regime_rotation_baselines_20260627/monthly_v1/monthly_regime_reversal_equity.csv`

Command:

```bash
.venv/bin/python scripts/test_regime_rotation_baselines.py --out labs/results/regime_rotation_baselines_20260627/monthly_v1
```

Verification:

```bash
.venv/bin/python -m py_compile scripts/test_regime_rotation_baselines.py
```

## Results

Monthly regime momentum, 30-day formation:

| Metric | Value |
|---|---:|
| Windows | 21 |
| Traded months | 13 |
| Wins/losses | 8 / 5 |
| Additive return | +60278.80 bps |
| Average traded-month return | +4636.83 bps |
| Compounded return | +132109.23 bps |
| Final cash from 100 USDT | 1421.09 USDT |
| Max drawdown | -5214.28 bps |

Formation-window sweep:

| Formation window | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Max drawdown | Artifact |
|---|---:|---:|---:|---:|---:|---|
| 30 days | 13 | 8 / 5 | 1421.09 USDT | +132109.23 bps | -5214.28 bps | `labs/results/regime_rotation_baselines_20260627/monthly_v1/summary.json` |
| 45 days | 10 | 7 / 3 | 862.05 USDT | +76204.81 bps | -2551.85 bps | `labs/results/regime_rotation_baselines_20260627/monthly_form45/summary.json` |
| 60 days | 13 | 9 / 4 | 1933.27 USDT | +183327.05 bps | -2551.85 bps | `labs/results/regime_rotation_baselines_20260627/monthly_form60/summary.json` |
| 90 days | 14 | 8 / 6 | 351.09 USDT | +25108.63 bps | -5609.10 bps | `labs/results/regime_rotation_baselines_20260627/monthly_form90/summary.json` |

Cost stress for 60-day formation:

| Roundtrip fee | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Artifact |
|---|---:|---:|---:|---:|---|
| 20 bps | 13 | 9 / 4 | 1933.27 USDT | +183327.05 bps | `labs/results/regime_rotation_baselines_20260627/monthly_form60/summary.json` |
| 40 bps | 13 | 9 / 4 | 1889.91 USDT | +178990.76 bps | `labs/results/regime_rotation_baselines_20260627/monthly_form60_fee40/summary.json` |
| 80 bps | 13 | 9 / 4 | 1805.84 USDT | +170583.66 bps | `labs/results/regime_rotation_baselines_20260627/monthly_form60_fee80/summary.json` |

Causal formation-window selection:

The next test selected the formation window using only prior months, then applied that selected rule to the next unseen month. Candidate formation windows were 30, 45, 60, and 90 days. The selector could choose no-trade if prior evidence was not good enough.

| Calibration window | Validation windows | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Max drawdown | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| 3 months | 18 | 6 | 3 / 3 | 468.86 USDT | +36885.60 bps | -2551.85 bps | `labs/results/regime_rotation_causal_selection_20260627/cal3_v1/summary.json` |
| 6 months | 15 | 9 | 6 / 3 | 868.84 USDT | +76884.02 bps | -2551.85 bps | `labs/results/regime_rotation_causal_selection_20260627/cal6_v1/summary.json` |
| 9 months | 12 | 6 | 4 / 2 | 774.51 USDT | +67450.75 bps | -2551.85 bps | `labs/results/regime_rotation_causal_selection_20260627/cal9_v1/summary.json` |

6-month selector fee stress:

| Roundtrip fee | Validation windows | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Artifact |
|---|---:|---:|---:|---:|---:|---|
| 20 bps | 15 | 9 | 6 / 3 | 868.84 USDT | +76884.02 bps | `labs/results/regime_rotation_causal_selection_20260627/cal6_v1/summary.json` |
| 80 bps | 15 | 9 | 6 / 3 | 828.26 USDT | +72826.00 bps | `labs/results/regime_rotation_causal_selection_20260627/cal6_fee80_v1/summary.json` |

Concentration check:

- Excluding `ZECUSDT` broke the 6-month causal selector: 100 USDT fell to 40.16 USDT, with 2 / 4 wins/losses on traded months.
- Artifact: `labs/results/regime_rotation_causal_selection_20260627/cal6_exclude_zec_v1/summary.json`

## Generalized Alternate-Data Tests

The next round generalized the selector beyond formation length. The new runner searches formation window, top-k allocation, market-regime threshold, and minimum selected-symbol momentum, while still selecting parameters only from prior monthly windows.

Script:

- `scripts/test_regime_rotation_generalized.py`

Dedicated note:

- `docs/research/regime-rotation-generalization-2026-06-27.md`

Five-year high-volume 5m universe, excluding the earlier ZEC/TAO driver:

| Test | Validation windows | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Max drawdown | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| Generalized cal12 | 45 | 15 | 9 / 6 | 451.46 USDT | +35145.86 bps | -4312.00 bps | `labs/results/regime_rotation_generalized_20260627/vol5y_cal12_v1/summary.json` |
| Generalized cal12, 80 bps fee | 45 | 15 | 9 / 6 | 413.98 USDT | +31398.04 bps | -4404.39 bps | `labs/results/regime_rotation_generalized_20260627/vol5y_cal12_fee80_v1/summary.json` |
| Older single-winner cal12 | 45 | 15 | 7 / 8 | 310.40 USDT | +21039.82 bps | -4312.00 bps | `labs/results/regime_rotation_causal_selection_20260627/vol5y_old_cal12_v1/summary.json` |

Twenty-seven-month 15m cross-interval dataset:

| Test | Validation windows | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Max drawdown | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| Generalized cal6 | 18 | 10 | 7 / 3 | 596.62 USDT | +49662.14 bps | -2239.90 bps | `labs/results/regime_rotation_generalized_20260627/top27m15m_cal6_v1/summary.json` |
| Older single-winner cal6 | 18 | 11 | 7 / 4 | 941.32 USDT | +84132.32 bps | -3388.36 bps | `labs/results/regime_rotation_causal_selection_20260627/top27m15m_old_cal6_v1/summary.json` |
| Older single-winner cal6, 80 bps fee | 18 | 11 | 7 / 4 | 886.43 USDT | +78643.37 bps | -3527.62 bps | `labs/results/regime_rotation_causal_selection_20260627/top27m15m_old_cal6_fee80_v1/summary.json` |

Decision:

- The generalized selector improves the five-year high-volume result and survives higher fee stress.
- The shorter 27m/15m dataset shows that wider parameter search can overfit; the simpler single-winner selector remains better there.
- No promotion. A follow-up causal meta-selector was created in `scripts/test_regime_rotation_meta_selector.py` and documented in `docs/research/regime-rotation-generalization-2026-06-27.md`; the guarded version is safer than the unguarded selector but remains research-only.

Monthly regime reversal:

| Metric | Value |
|---|---:|
| Windows | 21 |
| Traded months | 8 |
| Wins/losses | 2 / 6 |
| Additive return | -4377.63 bps |
| Compounded return | -5210.00 bps |
| Final cash from 100 USDT | 47.90 USDT |
| Max drawdown | -5746.20 bps |

## Interpretation

The continuation experiments showed a sharp contrast:

- Intraday ML/cascade policies had high AUC but failed the previous-window trade path.
- Monthly regime momentum gave a positive multi-window spot-only baseline with fewer decisions and much lower turnover.
- Monthly reversal did not work; the useful signal was trend continuation after positive broad-market regimes, not buying losers after weak regimes.

This suggests the next research direction should not only tune intraday thresholds. It should compare the intraday candidate generator against slower regime-aware allocation baselines.

## Risks

- Only 21 monthly windows were tested.
- A few large crypto moves dominate the result.
- The rule is symbol-concentrated in some months and currently depends heavily on `ZECUSDT`.
- It does not model minimum notional, dust, spread variation, or missed fills beyond the 20 bps roundtrip fee.
- It is not yet walk-forward optimized over formation length, holding length, or universe selection.
- It must be checked against listing-date bias and halal screening expiry.

## Next Tests

1. Require top-symbol confirmation by both absolute and cross-sectional momentum.
2. Add volatility scaling or volatility caps.
3. Add a stop/no-trade rule after a large adverse move inside the holding month.
4. Compare against equal-weight hold and no-trade with compounded equity curves.
5. Check symbol concentration and remove months dominated by one listing artifact.
6. Extend the test to older data or an external universe before treating this as robust.
7. Test concentration controls that do not destroy the edge, such as top-2 split allocation, volatility caps, or max symbol exposure.

# Regime Rotation Generalization

Status: positive alternate-data research, not promoted

Date: 2026-06-27

## Summary

The monthly regime-momentum baseline was generalized and retested on different local datasets. The generalized runner searches, causally, over formation length, top-k allocation, market-regime threshold, and minimum selected-symbol momentum. It still emits only research rows and deducts the configured roundtrip fee from every traded month.

The result is encouraging but not final:

- On the 5-year high-volume 5m universe, the generalized selector improved the older single-winner selector.
- On the shorter 27-month 15m universe, the simpler single-winner selector remained better than the wider generalized search.
- Therefore, the best current conclusion is not "the generalized policy is best"; it is "monthly regime momentum transfers better than the intraday blocker, but wider parameter freedom can overfit shorter histories."

## New Script

- `scripts/test_regime_rotation_generalized.py`

Parameters searched:

- Formation windows: `30,45,60,90,120` days.
- Allocation: top `1,2,3` prior-window symbols, equal-weight when top-k > 1.
- Market thresholds: `-500,0,500,1000` bps prior-window equal-weight return.
- Minimum selected formation return: `0,500,1000,2000` bps.
- Selector: choose policy parameters using prior monthly windows only.
- Fee: 20 bps default; 80 bps stress runs were also tested.

Verification:

```bash
.venv/bin/python -m py_compile scripts/test_regime_rotation_generalized.py
```

## Five-Year Volume-Universe Test

Dataset:

- `data/klines/public_5y_top_halal_volume_5m`
- Symbols: `ADAUSDT`, `AVAXUSDT`, `BNBUSDT`, `BTCUSDT`, `DOGEUSDT`, `ETHUSDT`, `SHIBUSDT`, `SOLUSDT`, `TRXUSDT`, `XRPUSDT`
- Range: approximately 2021-06-26 to 2026-06-26.
- This dataset does not include the prior 2-year ZEC/TAO driver, so it is a useful alternate-universe check.

| Test | Windows | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Max drawdown | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| Generalized cal6 | 51 | 21 | 11 / 10 | 221.95 USDT | +12194.91 bps | -4312.00 bps | `labs/results/regime_rotation_generalized_20260627/vol5y_cal6_v1/summary.json` |
| Generalized cal12 | 45 | 15 | 9 / 6 | 451.46 USDT | +35145.86 bps | -4312.00 bps | `labs/results/regime_rotation_generalized_20260627/vol5y_cal12_v1/summary.json` |
| Generalized cal18 | 39 | 15 | 8 / 7 | 316.60 USDT | +21660.29 bps | -4761.46 bps | `labs/results/regime_rotation_generalized_20260627/vol5y_cal18_v1/summary.json` |
| Generalized cal12, 80 bps fee | 45 | 15 | 9 / 6 | 413.98 USDT | +31398.04 bps | -4404.39 bps | `labs/results/regime_rotation_generalized_20260627/vol5y_cal12_fee80_v1/summary.json` |
| Top-2/top-3 only cal12 | 45 | 21 | 12 / 9 | 302.58 USDT | +20257.54 bps | -3718.13 bps | `labs/results/regime_rotation_generalized_20260627/vol5y_cal12_top23_v1/summary.json` |
| Older single-winner cal12 | 45 | 15 | 7 / 8 | 310.40 USDT | +21039.82 bps | -4312.00 bps | `labs/results/regime_rotation_causal_selection_20260627/vol5y_old_cal12_v1/summary.json` |

Decision for this dataset: the generalized cal12 policy is the best tested 5-year volume-universe variant. It beats the older single-winner selector and survives 80 bps fee stress, but drawdown is still high and the validation rows are monthly, not trade-dense.

## Twenty-Seven-Month 15m Cross-Interval Test

Dataset:

- `data/klines/public_27m_top_halal_15m`
- Interval: 15m.
- Range: 2024-03-23 to 2026-06-22.
- Usable broad-coverage symbols under `min_symbol_rows=70000`: `BNBUSDT`, `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `WLDUSDT`, `XRPUSDT`, `ZECUSDT`, `TAOUSDT`.

| Test | Windows | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Max drawdown | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| Generalized cal6 | 18 | 10 | 7 / 3 | 596.62 USDT | +49662.14 bps | -2239.90 bps | `labs/results/regime_rotation_generalized_20260627/top27m15m_cal6_v1/summary.json` |
| Generalized cal9 | 15 | 8 | 5 / 3 | 759.26 USDT | +65926.17 bps | -2239.90 bps | `labs/results/regime_rotation_generalized_20260627/top27m15m_cal9_v1/summary.json` |
| Generalized cal6, 80 bps fee | 18 | 10 | 7 / 3 | 565.49 USDT | +46548.66 bps | -2299.90 bps | `labs/results/regime_rotation_generalized_20260627/top27m15m_cal6_fee80_v1/summary.json` |
| Older single-winner cal6 | 18 | 11 | 7 / 4 | 941.32 USDT | +84132.32 bps | -3388.36 bps | `labs/results/regime_rotation_causal_selection_20260627/top27m15m_old_cal6_v1/summary.json` |
| Older single-winner cal9 | 15 | 8 | 5 / 3 | 767.97 USDT | +66797.44 bps | -2239.90 bps | `labs/results/regime_rotation_causal_selection_20260627/top27m15m_old_cal9_v1/summary.json` |
| Older single-winner cal6, 80 bps fee | 18 | 11 | 7 / 4 | 886.43 USDT | +78643.37 bps | -3527.62 bps | `labs/results/regime_rotation_causal_selection_20260627/top27m15m_old_cal6_fee80_v1/summary.json` |

Decision for this dataset: the generalized policy is positive, but the older simpler selector is better. The shorter cross-interval dataset is vulnerable to overfitting when the selector can choose too many policy shapes.

## Lessons

- Monthly regime momentum transfers to a different 5-year high-volume universe that excludes `ZECUSDT`.
- The 5-year generalized result is much less explosive than the earlier ZEC-heavy two-year result, which is healthier evidence but still not promotion-grade.
- Top-k diversification reduced drawdown on 5y data but also cut return, so diversification is a risk lever, not a free improvement.
- More parameter freedom is not always better. On the 27m/15m dataset, the simpler formation-window selector beat the wider generalized search.
- Do not promote until there is a pre-registered selector that chooses between simple and generalized policies before each validation block, plus external or longer-history confirmation.

## Next Decision

Keep monthly regime rotation as a serious slow-strategy baseline. For the next research pass, build a meta-selector that can choose between:

- simple single-winner formation selection,
- generalized top-k allocation,
- top-k-only risk mode,
- no-trade.

The meta-selector must be trained only on prior windows and judged on unseen monthly windows. It should penalize drawdown, symbol concentration, and short calibration histories.

## Meta-Selector Follow-Up

Date: 2026-06-28

A causal meta-selector was added:

- `scripts/test_regime_rotation_meta_selector.py`
- ExecPlan: `docs/exec-plans/active/0019-regime-rotation-meta-selector.md`

Families:

- `simple`: single prior-window winner, market threshold 0, no selected-symbol minimum beyond being the winner.
- `generalized`: full parameter set from the generalized script.
- `topk_risk`: top-2/top-3 allocation with non-negative market threshold.
- `no_trade`: explicit zero-return candidate.

The first unguarded version failed on the short 27m/15m dataset:

- Artifact: `labs/results/regime_rotation_meta_selector_20260628/top27m15m_cal6_v1/summary.json`
- Result: 100 USDT to 420.38 USDT, 11 trades, 7 / 4 wins/losses.
- Interpretation: family switching with only 6 months of calibration overfit relative to the simple selector.

A guarded version was then tested. It disables complex families (`generalized`, `topk_risk`) unless the calibration window is at least 12 months.

| Test | Windows | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Max drawdown | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| 5y volume cal12 guarded | 45 | 15 | 9 / 6 | 451.46 USDT | +35145.86 bps | -4312.00 bps | `labs/results/regime_rotation_meta_selector_20260628/vol5y_cal12_guard12_v1/summary.json` |
| 5y volume cal12 guarded, 80 bps fee | 45 | 15 | 9 / 6 | 413.98 USDT | +31398.04 bps | -4404.39 bps | `labs/results/regime_rotation_meta_selector_20260628/vol5y_cal12_guard12_fee80_v1/summary.json` |
| 27m/15m cal6 guarded | 18 | 11 | 7 / 4 | 941.32 USDT | +84132.32 bps | -3388.36 bps | `labs/results/regime_rotation_meta_selector_20260628/top27m15m_cal6_guard12_v1/summary.json` |
| 27m/15m cal6 guarded, 80 bps fee | 18 | 11 | 7 / 4 | 886.43 USDT | +78643.37 bps | -3527.62 bps | `labs/results/regime_rotation_meta_selector_20260628/top27m15m_cal6_guard12_fee80_v1/summary.json` |
| 27m/15m cal9 guarded | 15 | 8 | 5 / 3 | 767.97 USDT | +66797.44 bps | -2239.90 bps | `labs/results/regime_rotation_meta_selector_20260628/top27m15m_cal9_guard12_v1/summary.json` |

Decision:

- The guarded meta-selector is better than the unguarded version because it keeps the 5y generalized winner and falls back to the simple winner on shorter histories.
- It does not beat the best per-dataset baseline; it ties the current best known choice for each tested dataset.
- Treat it as a conservative selector policy, not a promoted trading strategy.

## Exit Overlay Follow-Up

Date: 2026-06-28

Two exit-overlay scripts were added:

- Fixed diagnostic grid: `scripts/test_regime_rotation_exit_overlay.py`
- Causal exit selector: `scripts/test_regime_rotation_causal_exit_overlay.py`
- ExecPlan: `docs/exec-plans/active/0020-regime-rotation-exit-overlay.md`

The fixed grid tested stop values `0,1500,2500,3500,5000` bps and take-profit values `0,3000,5000,8000,12000` bps. Take-profit caps generally hurt because they cut off the monthly trend winners.

| Test | Best fixed overlay | Final cash from 100 USDT | Compounded return | Max drawdown | Artifact |
|---|---|---:|---:|---:|---|
| 5y guarded selector | 2500 bps stop, no target | 504.73 USDT | +40473.14 bps | -2955.10 bps | `labs/results/regime_rotation_exit_overlay_20260628/vol5y_guard12_grid_v1/summary.json` |
| 5y guarded selector, 80 bps fee | 2500 bps stop, no target | 463.45 USDT | +36345.12 bps | -3056.13 bps | `labs/results/regime_rotation_exit_overlay_20260628/vol5y_guard12_grid_fee80_v1/summary.json` |
| 27m/15m guarded selector | 1500 bps stop, no target | 946.17 USDT | +84616.56 bps | -1520.00 bps | `labs/results/regime_rotation_exit_overlay_20260628/top27m15m_guard12_grid_v1/summary.json` |
| 27m/15m guarded selector, 80 bps fee | 1500 bps stop, no target | 891.52 USDT | +79152.45 bps | -1580.00 bps | `labs/results/regime_rotation_exit_overlay_20260628/top27m15m_guard12_grid_fee80_v1/summary.json` |

Causal exit selection was then tested with stop values `0,1500,2500,3500,5000` and no take-profit cap:

| Test | Post-warmup windows | Causal exit cash | Same-window no-overlay cash | Same-window best fixed cash | Decision |
|---|---:|---:|---:|---:|---|
| 5y exit calibration 6 | 39 | 353.00 USDT | 408.43 USDT | 489.57 USDT at 2500 bps stop | Rejected |
| 5y exit calibration 12 | 33 | 428.32 USDT | 400.13 USDT | 479.61 USDT at 2500 bps stop | Improves no-overlay, lags fixed diagnostic |
| 27m/15m exit calibration 6 | 12 | 694.02 USDT | 978.42 USDT | 978.42 USDT with no overlay | Rejected |

Decision:

- Fixed stops are useful diagnostics and can reduce drawdown.
- The best stop differs by dataset, so full-validation stop choice is not promotable.
- Causal stop switching is not robust yet; it helps one 5y post-warmup slice but hurts the 27m/15m slice.
- Keep the entry selector as the current safer monthly-rotation result. Do not add an exit overlay until stop choice is pre-registered or validated over longer history.
